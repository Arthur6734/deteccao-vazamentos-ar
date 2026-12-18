"""Transforma alarmes amostra a amostra em eventos, usando o TEMPO REAL."""

import pandas as pd


def mask_to_events(df: pd.DataFrame, mask_col: str, cfg: dict) -> pd.DataFrame:
    """Agrupa amostras em alarme em eventos.

    Duas amostras ficam no mesmo evento se a distância entre elas, em segundos
    reais, for no máximo 'juntar_se_intervalo_ate_s'. A duração conta só as
    amostras em alarme (não soma paradas ou buracos no meio).
    """
    t_col = cfg["dados"]["coluna_tempo"]
    max_gap = cfg["eventos"]["juntar_se_intervalo_ate_s"]
    a = df.loc[df[mask_col], [t_col, "etapa", "residuo", "conjunto"]].copy()
    if a.empty:
        return pd.DataFrame(columns=["inicio", "fim", "duracao_s", "etapa", "residuo_max", "conjunto"])
    new_event = a[t_col].diff().dt.total_seconds().gt(max_gap + 1) | a[t_col].diff().isna()
    a["evento"] = new_event.cumsum()
    ev = a.groupby("evento").agg(
        inicio=(t_col, "min"),
        fim=(t_col, "max"),
        duracao_s=(t_col, "size"),
        etapa=("etapa", lambda s: s.mode().iloc[0]),
        residuo_max=("residuo", lambda s: s.abs().max()),
        conjunto=("conjunto", "first"),
    )
    return ev.reset_index(drop=True)


def overlap_fraction(ev_a: pd.DataFrame, ev_b: pd.DataFrame, tol_s: int = 0) -> float:
    """Fração dos eventos de A que se sobrepõem (com tolerância) a algum evento de B."""
    if ev_a.empty:
        return float("nan")
    tol = pd.Timedelta(seconds=tol_s)
    hits = 0
    for _, e in ev_a.iterrows():
        if ((ev_b["inicio"] - tol <= e["fim"]) & (ev_b["fim"] + tol >= e["inicio"])).any():
            hits += 1
    return hits / len(ev_a)
