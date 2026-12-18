"""Casos (períodos) do estudo, divisão por horas de produção, referência adaptativa e corte do sensor."""

import numpy as np
import pandas as pd

# Cada caso é um período contínuo com um mesmo "regime" de vazão.
# Nov/2026 foi dividido em dois porque a base mudou de < 25 para ~92 L/min
# depois de uma parada da máquina (14 a 17/11).
CASES = [
    {"caso": "jul_2025", "arquivo": "data/raw/vazao_ar_desbobinador.csv.gz", "inicio": None, "fim": None},
    {"caso": "jan_2026", "arquivo": "data/raw/vazao_ar_desbobinador_2026-01.csv.gz", "inicio": None, "fim": None},
    {"caso": "jul_2026", "arquivo": "data/raw/vazao_ar_desbobinador_2026-07.csv.gz", "inicio": None, "fim": None},
    {"caso": "nov_2026_a", "arquivo": "data/raw/vazao_ar_desbobinador_2026-11.csv.gz",
     "inicio": "2026-11-01", "fim": "2026-11-16"},
    {"caso": "nov_2026_b", "arquivo": "data/raw/vazao_ar_desbobinador_2026-11.csv.gz",
     "inicio": "2026-11-16", "fim": "2026-12-01"},
]

SENSOR_CUTOFF_LPM = 25.0   # o sensor nunca registra 1 a 24 L/min: abaixo de 25 ele mostra 0


def split_by_production_hours(df: pd.DataFrame, train_frac: float, val_frac: float) -> pd.DataFrame:
    """Divide no tempo pelas HORAS DE PRODUÇÃO (não pelo calendário).

    Por quê: a máquina para em fins de semana e por falta de demanda. Dividir
    pelo calendário deixaria conjuntos com pouquíssima produção.
    """
    df = df.copy()
    prod_time = df.loc[df["em_producao"], "timestamp"]
    n = len(prod_time)
    t_val = prod_time.iloc[int(n * train_frac)]
    t_test = prod_time.iloc[int(n * (train_frac + val_frac))]
    df["conjunto"] = np.select([df["timestamp"] < t_val, df["timestamp"] < t_test],
                               ["treino", "validacao"], "teste")
    return df


def add_adaptive_reference(df: pd.DataFrame, window_s: int = 24 * 3600, gap_s: int = 600) -> pd.DataFrame:
    """Referência adaptativa: mediana do resíduo nas últimas 24 h DE PRODUÇÃO.

    O detector compara o piso dos últimos 10 min com o que era normal nas 24 h
    de produção anteriores (deixando 10 min de folga). Assim ele acompanha
    mudanças lentas de regime (dias/semanas) e continua sensível a subidas
    mais rápidas, como um vazamento que cresce em horas.
    """
    df = df.copy()
    prod = df["em_producao"] & df["etapa_avaliada"]
    r = df.loc[prod, "residuo"]
    ref = r.rolling(window_s, min_periods=3600).median().shift(gap_s)
    df["referencia_24h"] = ref.reindex(df.index)
    df["piso_10min_adaptativo"] = df["piso_600s"] - df["referencia_24h"]
    return df


def inject_ramps_with_cutoff(part: pd.DataFrame, starts: list, max_lpm: float, ramp_s: int, hold_s: int,
                             cutoff: float = SENSOR_CUTOFF_LPM) -> pd.DataFrame:
    """Vazamento em rampa somado à vazão, respeitando o corte do sensor.

    Quando a leitura real é 0, a vazão verdadeira está entre 0 e 24 L/min
    (desconhecida). Hipótese conservadora: ela era 0. Então a nova leitura
    só aparece se o vazamento sozinho chegar a 25 L/min; senão continua 0.
    """
    out = part.copy()
    out["vazamento_id"] = -1
    out["vazamento_lpm"] = 0.0
    for k, s in enumerate(starts):
        dt = (out["timestamp"] - s).dt.total_seconds()
        win = (dt >= 0) & (dt < ramp_s + hold_s)
        size = np.clip(dt[win] / ramp_s, 0, 1) * max_lpm
        reading = out.loc[win, "vazao_ar_lpm"]
        new = np.where(reading > 0, reading + size, np.where(size >= cutoff, size, 0.0))
        out.loc[win, "vazao_ar_lpm"] = new
        out.loc[win, "vazamento_lpm"] = size
        out.loc[win, "vazamento_id"] = k
    out["residuo"] = out["vazao_ar_lpm"] - out["p50_etapa"]
    return out
