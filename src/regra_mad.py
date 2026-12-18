"""Simulação em Python da regra estatística (MAD) que roda no CLP a 1 Hz.

A lógica reproduz o bloco de alarme do CLP, segundo a segundo:
- alerta: |resíduo| >= k_alerta * MAD por t_alerta_s segundos seguidos;
- crítico: |resíduo| >= k_critico * MAD (ou >= limite absoluto) por t_critico_s segundos;
- o evento abre no primeiro alarme, fecha após 'liberacao_s' segundos sem alarme
  e depois espera 'cooldown_s' segundos antes de poder abrir outro.
Fora de produção (velocidade baixa ou etapa inválida) os contadores zeram.
"""

import numpy as np
import pandas as pd


def run_mad_rule(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = cfg["regra_mad"]
    t_col = cfg["dados"]["coluna_tempo"]

    # Só avaliamos etapas com baseline confiável; buracos no tempo também zeram os contadores.
    active = (df["em_producao"] & df["etapa_avaliada"]).to_numpy()
    gap = df[t_col].diff().dt.total_seconds().ne(1).to_numpy()
    res_abs = df["residuo"].abs().to_numpy()
    mad_v = df["mad_etapa"].to_numpy()

    n = len(df)
    in_event = np.zeros(n, dtype=bool)
    warn_cnt = crit_cnt = idle_cnt = cooldown = 0
    latch = False
    events = []
    start = None

    for i in range(n):
        if gap[i] or not active[i]:
            # Mesmo comportamento do CLP: fora de produção tudo é zerado.
            if latch:
                events.append((start, i - 1))
            warn_cnt = crit_cnt = idle_cnt = cooldown = 0
            latch = False
            if not active[i]:
                continue
        warn = res_abs[i] >= p["k_alerta"] * mad_v[i]
        crit = (res_abs[i] >= p["k_critico"] * mad_v[i]) or (
            p["usar_limite_absoluto"] and res_abs[i] >= p["limite_absoluto_critico"])
        warn_cnt = warn_cnt + 1 if warn else 0
        crit_cnt = crit_cnt + 1 if crit else 0
        alarm = warn_cnt >= p["t_alerta_s"] or crit_cnt >= p["t_critico_s"]

        if not latch and alarm and cooldown == 0:
            latch, start, idle_cnt = True, i, 0
        if latch:
            in_event[i] = True
            idle_cnt = idle_cnt + 1 if not alarm else 0
            if idle_cnt >= p["liberacao_s"]:
                events.append((start, i))
                latch, cooldown = False, p["cooldown_s"]
        elif cooldown > 0:
            cooldown -= 1
    if latch:
        events.append((start, n - 1))

    ev = pd.DataFrame([{
        "inicio": df[t_col].iloc[s],
        "fim": df[t_col].iloc[e],
        "duracao_s": int(e - s + 1),          # índices consecutivos sem buraco = segundos reais
        "etapa": df["etapa"].iloc[s],
        "residuo_max": float(df["residuo"].iloc[s:e + 1].abs().max()),
        "conjunto": df["conjunto"].iloc[s],
    } for s, e in events])
    out = df[[t_col]].copy()
    out["alarme_mad"] = in_event
    return out, ev
