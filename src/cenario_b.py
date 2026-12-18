"""Cenário B: vazamento abrupto que só aparece quando uma etapa específica está ativa.

Representa, por exemplo, uma mangueira partida ou uma conexão de cilindro que
vaza apenas quando a válvula daquela etapa pressuriza o cilindro. Segundo a
experiência de campo, esses vazamentos aparecem de uma vez e passam de 50 L/min,
e podem ocorrer em qualquer etapa.
"""

import numpy as np
import pandas as pd

from src.casos import SENSOR_CUTOFF_LPM


def sample_step_leaks(part: pd.DataFrame, n: int, window_s: int, min_active_s: int,
                      rng: np.random.Generator, max_tries: int = 20000) -> list:
    """Sorteia (início, etapa) para cada vazamento.

    A etapa é sorteada entre as etapas avaliadas e precisa ficar ativa por pelo
    menos 'min_active_s' segundos dentro da janela; senão, sorteia de novo.
    """
    t = part["timestamp"].reset_index(drop=True)
    step = part["etapa"].reset_index(drop=True)
    usable = (part["em_producao"] & part["etapa_avaliada"]).reset_index(drop=True)
    steps = sorted(step[usable].unique())
    t0, t1 = t.iloc[0], t.iloc[-1] - pd.Timedelta(seconds=window_s)
    leaks, tries = [], 0
    while len(leaks) < n and tries < max_tries:
        tries += 1
        s = t0 + pd.Timedelta(seconds=int(rng.integers(0, int((t1 - t0).total_seconds()))))
        e = s + pd.Timedelta(seconds=window_s)
        if any(not (e <= a or s >= a + pd.Timedelta(seconds=window_s)) for a, _ in leaks):
            continue
        chosen = steps[int(rng.integers(0, len(steps)))]
        inside = ((t >= s) & (t < e) & usable & (step == chosen)).sum()
        if inside >= min_active_s:
            leaks.append((s, chosen))
    return sorted(leaks)


def inject_step_leaks(part: pd.DataFrame, leaks: list, size_lpm: float, window_s: int,
                      cutoff: float = SENSOR_CUTOFF_LPM) -> pd.DataFrame:
    """Soma 'size_lpm' à vazão só nos segundos em que a etapa sorteada está ativa."""
    out = part.copy()
    out["vazamento_id"] = -1
    out["vazamento_lpm"] = 0.0
    for k, (s, chosen) in enumerate(leaks):
        dt = (out["timestamp"] - s).dt.total_seconds()
        win = (dt >= 0) & (dt < window_s)
        active = win & (out["etapa"] == chosen)
        reading = out.loc[active, "vazao_ar_lpm"]
        out.loc[active, "vazao_ar_lpm"] = np.where(reading > 0, reading + size_lpm,
                                                   size_lpm if size_lpm >= cutoff else 0.0)
        out.loc[active, "vazamento_lpm"] = size_lpm
        out.loc[win, "vazamento_id"] = k          # a janela inteira pertence ao evento
    out["residuo"] = out["vazao_ar_lpm"] - out["p50_etapa"]
    return out


def evaluate_step_leaks(df: pd.DataFrame, alarm: pd.Series, leaks: list, window_s: int) -> dict:
    """% detectado e atraso (min) entre o primeiro segundo com vazamento e o primeiro alarme."""
    delays = []
    for k, (s, _) in enumerate(leaks):
        in_leak = df["vazamento_id"] == k
        first_leak = df.loc[in_leak & (df["vazamento_lpm"] > 0), "timestamp"].min()
        hit = df.loc[in_leak & alarm & (df["timestamp"] >= first_leak), "timestamp"]
        if len(hit):
            delays.append((hit.iloc[0] - first_leak).total_seconds() / 60)
    return {"vazamentos": len(leaks), "detectados_pct": 100 * len(delays) / max(len(leaks), 1),
            "atraso_mediano_min": float(np.median(delays)) if delays else np.nan}
