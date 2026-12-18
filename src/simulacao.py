"""Vazamentos simulados: como um FAT feito nos dados.

Ideia: pegamos o período de teste (operação real), somamos um aumento de
vazão em momentos sorteados (o "vazamento") e verificamos se cada método
de alarme encontra esses vazamentos. Como sabemos onde eles foram colocados,
dá para contar acertos, alarmes falsos e o tempo até detectar.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.isolation_forest import FEATURES, build_features


# ----------------------------------------------------------------------------
# 1) Injeção dos vazamentos
# ----------------------------------------------------------------------------

def sample_leak_starts(test: pd.DataFrame, n_leaks: int, duration_s: int,
                       min_gap_s: int, rng: np.random.Generator) -> list[pd.Timestamp]:
    """Sorteia inícios de vazamento em trechos com a linha produzindo.

    Regras: o vazamento inteiro precisa cair em produção contínua (sem parada
    no meio) e dois vazamentos ficam separados por pelo menos 'min_gap_s'.
    """
    t = test["timestamp"]
    prod = test["em_producao"].to_numpy()
    # bloco = trecho contínuo em produção, sem buraco no tempo
    gap = t.diff().dt.total_seconds().ne(1).to_numpy() | ~prod
    block = np.cumsum(gap)
    candidates = []
    for _, idx in pd.Series(np.arange(len(test))).groupby(block):
        idx = idx.to_numpy()
        idx = idx[prod[idx]]
        if len(idx) > duration_s:
            candidates.extend(idx[: len(idx) - duration_s])  # cabe o vazamento inteiro
    candidates = np.array(candidates)

    starts = []
    for i in rng.permutation(candidates):
        ts = t.iloc[i]
        if all(abs((ts - s).total_seconds()) >= min_gap_s for s in starts):
            starts.append(ts)
        if len(starts) == n_leaks:
            break
    return sorted(starts)


def inject_leaks(test: pd.DataFrame, starts: list, delta_lpm: float, duration_s: int) -> pd.DataFrame:
    """Soma 'delta_lpm' à vazão durante cada vazamento (degrau, como uma mangueira que começa a vazar)."""
    out = test.copy()
    out["vazamento_id"] = -1
    for k, s in enumerate(starts):
        window = (out["timestamp"] >= s) & (out["timestamp"] < s + pd.Timedelta(seconds=duration_s))
        out.loc[window, "vazao_ar_lpm"] += delta_lpm
        out.loc[window, "vazamento_id"] = k
    out["residuo"] = out["vazao_ar_lpm"] - out["p50_etapa"]
    return out


# ----------------------------------------------------------------------------
# 2) Métodos de alarme
# ----------------------------------------------------------------------------

def consecutive_alarm(cond: pd.Series, segment: pd.Series, min_samples: int) -> pd.Series:
    """Alarme só depois de 'min_samples' segundos seguidos na condição (como o TON do CLP)."""
    run_id = (cond.ne(cond.shift()) | segment.ne(segment.shift())).cumsum()
    position = cond.groupby(run_id).cumcount() + 1          # 1, 2, 3... dentro da sequência
    return cond & (position >= min_samples)


def limit_rule(df: pd.DataFrame, upper_limit: pd.Series, ton_s: int = 3) -> pd.Series:
    """Regra do FB68: vazão > limite superior da etapa por 'ton_s' segundos.

    O TON com PT = 3 s, a 1 amostra por segundo, liga no 4º segundo seguido.
    """
    ul = df["etapa"].map(upper_limit)
    cond = df["em_producao"] & df["etapa_avaliada"] & (df["vazao_ar_lpm"] > ul)
    return consecutive_alarm(cond, df["segmento"], ton_s + 1)


def fit_iforests(train: pd.DataFrame, cfg: dict) -> dict:
    """Treina um Isolation Forest por etapa, só com dados de treino."""
    p = cfg["isolation_forest"]
    models = {}
    for step, g in train.groupby("etapa"):
        m = IsolationForest(n_estimators=p["n_estimators"], max_samples=p["max_samples"],
                            random_state=p["random_state"], n_jobs=-1)
        m.fit(g[FEATURES].to_numpy())
        models[step] = {"model": m, "train_scores": m.score_samples(g[FEATURES].to_numpy())}
    return models


def iforest_scores(df: pd.DataFrame, models: dict) -> pd.Series:
    """Nota de 'estranheza' de cada amostra (quanto MENOR, mais anômala)."""
    scores = pd.Series(np.nan, index=df.index)
    for step, mm in models.items():
        mask = df["etapa"] == step
        if mask.any():
            scores[mask] = mm["model"].score_samples(df.loc[mask, FEATURES].to_numpy())
    return scores


def iforest_rule(df: pd.DataFrame, scores: pd.Series, models: dict, quantile: float, min_cons: int) -> pd.Series:
    """Alarme quando a nota fica abaixo do limiar da etapa (quantil do treino) por 'min_cons' segundos."""
    thr = {s: np.quantile(mm["train_scores"], quantile) for s, mm in models.items()}
    cond = df["em_producao"] & df["etapa_avaliada"] & (scores < df["etapa"].map(thr))
    return consecutive_alarm(cond.fillna(False), df["segmento"], min_cons)


# ----------------------------------------------------------------------------
# 3) Avaliação
# ----------------------------------------------------------------------------

def evaluate(df: pd.DataFrame, alarm: pd.Series, starts: list, duration_s: int) -> dict:
    """Conta vazamentos detectados, atraso de detecção e alarmes fora dos vazamentos.

    - Detectado: houve alarme em algum momento durante o vazamento.
    - Atraso: segundos entre o início do vazamento e o primeiro alarme.
    - Alarme falso: início de alarme fora de qualquer vazamento simulado.
      Atenção: no teste real podem existir vazamentos de verdade, então parte
      desses "falsos" pode não ser falsa. É uma limitação a declarar.
    """
    t = df["timestamp"]
    delays = []
    for s in starts:
        win = (t >= s) & (t < s + pd.Timedelta(seconds=duration_s)) & alarm
        if win.any():
            delays.append((t[win].iloc[0] - s).total_seconds())
    onset = alarm & ~alarm.shift(fill_value=False)
    outside = onset & (df["vazamento_id"] < 0)
    prod_h = (df["em_producao"] & df["etapa_avaliada"]).sum() / 3600
    return {
        "vazamentos": len(starts),
        "detectados": len(delays),
        "taxa_deteccao_pct": 100 * len(delays) / len(starts),
        "atraso_mediano_s": float(np.median(delays)) if delays else np.nan,
        "alarmes_fora_por_hora": outside.sum() / prod_h,
    }


def prepare_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Recalcula os atributos do Isolation Forest (depois de mexer na vazão)."""
    return build_features(df, cfg)
