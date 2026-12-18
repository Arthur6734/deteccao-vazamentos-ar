"""Padrão normal de vazão por etapa (mediana e MAD), aprendido só no treino."""

import numpy as np
import pandas as pd


def mad(x: np.ndarray) -> float:
    """MAD = mediana dos desvios absolutos em relação à mediana.

    É uma medida de dispersão robusta: poucos picos (possíveis vazamentos)
    quase não alteram o valor. Por isso NÃO cortamos outliers antes.
    """
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def fit_baseline(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Calcula mediana (p50) e MAD da vazão por etapa usando apenas o treino."""
    flow = cfg["dados"]["coluna_vazao"]
    train = df[(df["conjunto"] == "treino") & df["em_producao"]]
    rows = []
    for step, g in train.groupby("etapa"):
        x = g[flow].to_numpy()
        rows.append({
            "etapa": step,
            "n_treino": len(x),
            "p50": float(np.median(x)),
            "mad": mad(x),
            "p90": float(np.percentile(x, 90)),
        })
    base = pd.DataFrame(rows)
    base["mad_efetivo"] = base["mad"].clip(lower=cfg["baseline"]["mad_minimo"])
    base["avaliada"] = base["n_treino"] >= cfg["baseline"]["min_amostras_etapa"]
    return base.sort_values("etapa").reset_index(drop=True)


def add_residual(df: pd.DataFrame, base: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Resíduo = vazão medida - mediana da etapa (quanto a vazão fugiu do normal)."""
    flow = cfg["dados"]["coluna_vazao"]
    df = df.copy()
    df["p50_etapa"] = df["etapa"].map(base.set_index("etapa")["p50"])
    df["mad_etapa"] = df["etapa"].map(base.set_index("etapa")["mad_efetivo"])
    # Etapas sem baseline (ou linhas sem etapa) ficam como não avaliadas.
    df["etapa_avaliada"] = df["etapa"].map(base.set_index("etapa")["avaliada"]).eq(True)
    df["residuo"] = df[flow] - df["p50_etapa"]
    return df
