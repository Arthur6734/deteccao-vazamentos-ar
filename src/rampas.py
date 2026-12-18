"""Vazamentos que crescem aos poucos (rampa) e detectores de alerta antecipado.

Pergunta: com quantos L/min de vazamento cada detector avisa, e quantos
minutos antes de o vazamento chegar ao tamanho crítico (+20 L/min)?
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.isolation_forest import FEATURES, build_features
from src.simulacao import consecutive_alarm

FEATURES_PISO = FEATURES + ["piso_60s", "piso_600s"]


# ---------------------------------------------------------------------------
# Atributo de domínio: o "piso" da vazão
# ---------------------------------------------------------------------------

def add_floor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mediana móvel do resíduo em 60 s e em 10 min.

    Por quê: a vazão pulsa a cada ~30 s (variação normal do processo). Um
    vazamento quase não muda os picos, mas levanta a base da curva. A mediana
    de uma janela maior que o ciclo ignora os pulsos e acompanha essa base.
    Calculada por bloco contínuo de produção (a mangueira vaza em qualquer
    etapa; por isso a janela atravessa trocas de etapa, mas não paradas).
    """
    df = df.copy()
    block = (df["timestamp"].diff().dt.total_seconds().ne(1) | ~df["em_producao"]).cumsum()
    g = df.groupby(block)["residuo"]
    df["piso_60s"] = g.transform(lambda s: s.rolling(60, min_periods=60).median())
    df["piso_600s"] = g.transform(lambda s: s.rolling(600, min_periods=300).median())
    return df


def all_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Atributos do Isolation Forest + atributos de piso (NaN viram 0 = 'sem desvio')."""
    out = add_floor_features(build_features(df, cfg))
    out[["piso_60s", "piso_600s"]] = out[["piso_60s", "piso_600s"]].fillna(0.0)
    return out


# ---------------------------------------------------------------------------
# Injeção de vazamentos em rampa
# ---------------------------------------------------------------------------

def sample_ramp_starts(part: pd.DataFrame, n: int, window_s: int, min_prod_frac: float,
                       rng: np.random.Generator) -> list[pd.Timestamp]:
    """Sorteia inícios pelo relógio, sem sobreposição, exigindo produção na maior parte da janela.

    O vazamento continua existindo se a máquina parar; só não é avaliado parado.
    """
    t = part["timestamp"].reset_index(drop=True)
    prod = part["em_producao"].to_numpy()
    t0, t1 = t.iloc[0], t.iloc[-1] - pd.Timedelta(seconds=window_s)
    starts, tries = [], 0
    while len(starts) < n and tries < 20000:
        tries += 1
        s = t0 + pd.Timedelta(seconds=int(rng.integers(0, int((t1 - t0).total_seconds()))))
        e = s + pd.Timedelta(seconds=window_s)
        if any(not (e <= a or s >= a + pd.Timedelta(seconds=window_s)) for a in starts):
            continue
        inside = ((t >= s) & (t < e)).to_numpy()
        # fração da janela (em segundos de relógio) com a linha produzindo;
        # funciona com a tabela completa ou só com as linhas de produção
        if inside.sum() and prod[inside].sum() / window_s >= min_prod_frac:
            starts.append(s)
    return sorted(starts)


def inject_ramps(part: pd.DataFrame, starts: list, max_lpm: float, ramp_s: int, hold_s: int) -> pd.DataFrame:
    """Vazamento cresce linearmente de 0 a 'max_lpm' em 'ramp_s' e depois fica constante por 'hold_s'."""
    out = part.copy()
    out["vazamento_id"] = -1
    out["vazamento_lpm"] = 0.0
    for k, s in enumerate(starts):
        dt = (out["timestamp"] - s).dt.total_seconds()
        win = (dt >= 0) & (dt < ramp_s + hold_s)
        size = np.clip(dt[win] / ramp_s, 0, 1) * max_lpm
        out.loc[win, "vazao_ar_lpm"] = out.loc[win, "vazao_ar_lpm"] + size
        out.loc[win, "vazamento_lpm"] = size
        out.loc[win, "vazamento_id"] = k
    out["residuo"] = out["vazao_ar_lpm"] - out["p50_etapa"]
    return out


# ---------------------------------------------------------------------------
# Detectores (cada um devolve uma 'nota': quanto MAIOR, mais suspeito)
# ---------------------------------------------------------------------------

def fit_iforest_per_step(train: pd.DataFrame, feats: list, cfg: dict) -> dict:
    p = cfg["isolation_forest"]
    models = {}
    for step, g in train.groupby("etapa"):
        m = IsolationForest(n_estimators=p["n_estimators"], max_samples=p["max_samples"],
                            random_state=p["random_state"], n_jobs=-1).fit(g[feats].to_numpy())
        models[step] = m
    return models


def detector_scores(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Notas de todos os detectores na mesma escala 'maior = mais suspeito'."""
    s = pd.DataFrame(index=df.index)
    s["limite_etapa"] = df["residuo"] / df["mad_etapa"]          # nº de MADs acima da mediana
    s["piso_60s"] = df["piso_60s"]                               # L/min acima do normal (base)
    s["piso_10min"] = df["piso_600s"]
    for name, (mods, feats) in models.items():
        col = pd.Series(np.nan, index=df.index)
        for step, m in mods.items():
            mask = df["etapa"] == step
            if mask.any():
                col[mask] = -m.score_samples(df.loc[mask, feats].to_numpy())  # sinal invertido
        s[name] = col
    return s


def time_blocks(df: pd.DataFrame) -> pd.Series:
    """Numera trechos contínuos no tempo (um buraco > 1 s começa um novo trecho)."""
    return df["timestamp"].diff().dt.total_seconds().ne(1).cumsum()


def alarms_from_scores(df: pd.DataFrame, score: pd.Series, thr: float, confirm_s: int = 4) -> pd.Series:
    """Alarme = nota acima do limiar por 'confirm_s' segundos seguidos, em produção.

    Os 'segundos seguidos' não atravessam paradas nem buracos no tempo.
    """
    cond = df["em_producao"] & df["etapa_avaliada"] & (score > thr)
    return consecutive_alarm(cond.fillna(False), time_blocks(df), confirm_s)


def false_alarms_per_hour(df: pd.DataFrame, alarm: pd.Series) -> float:
    # início de alarme = alarme agora e não no segundo anterior (ou depois de um buraco no tempo)
    new_block = time_blocks(df).ne(time_blocks(df).shift())
    onset = alarm & (~alarm.shift(fill_value=False) | new_block)
    hours = (df["em_producao"] & df["etapa_avaliada"]).sum() / 3600
    return onset.sum() / hours


def calibrate(df_val: pd.DataFrame, score: pd.Series, target_per_h: float) -> float:
    """Escolhe, NA VALIDAÇÃO, o limiar mais sensível com no máximo 'target_per_h' alarmes falsos por hora."""
    valid = score[df_val["em_producao"] & df_val["etapa_avaliada"]].dropna()
    for q in [0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999, 1.0]:
        thr = float(valid.quantile(q))
        if false_alarms_per_hour(df_val, alarms_from_scores(df_val, score, thr)) <= target_per_h:
            return thr
    return float(valid.max())


def evaluate_ramps(df: pd.DataFrame, alarm: pd.Series, starts: list, ramp_s: int, hold_s: int,
                   max_lpm: float) -> dict:
    """Para cada vazamento: foi detectado? com qual tamanho? quantos minutos antes de chegar ao máximo?"""
    sizes, leads = [], []
    for s in starts:
        dt = (df["timestamp"] - s).dt.total_seconds()
        hit = alarm & (dt >= 0) & (dt < ramp_s + hold_s)
        if hit.any():
            first = dt[hit].iloc[0]
            sizes.append(min(first / ramp_s, 1) * max_lpm)
            leads.append(max(ramp_s - first, 0) / 60)
    n = len(starts)
    return {
        "vazamentos": n,
        "detectados_pct": 100 * len(sizes) / n,
        "detectados_antes_do_max_pct": 100 * sum(x > 0 for x in leads) / n,
        "tamanho_na_deteccao_lpm": float(np.median(sizes)) if sizes else np.nan,
        "antecedencia_min": float(np.median(leads)) if leads else np.nan,
    }
