"""Isolation Forest por etapa, treinado só no treino, com limiar fixado no treino."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["residuo", "residuo_abs", "media_movel", "desvio_movel", "zscore_movel"]


def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Atributos móveis calculados DENTRO de cada segmento contínuo.

    Janelas causais (só olham para o passado), como seria em operação.
    """
    w = cfg["isolation_forest"]["janelas_s"]
    df = df.copy()
    df["residuo_abs"] = df["residuo"].abs()
    g = df.groupby("segmento")["residuo"]
    df["media_movel"] = g.transform(lambda s: s.rolling(w["media"], min_periods=1).mean())
    df["desvio_movel"] = g.transform(lambda s: s.rolling(w["desvio"], min_periods=1).std(ddof=0))
    mean_z = g.transform(lambda s: s.rolling(w["zscore"], min_periods=1).mean())
    std_z = g.transform(lambda s: s.rolling(w["zscore"], min_periods=1).std(ddof=0))
    df["zscore_movel"] = ((df["residuo"] - mean_z) / std_z.replace(0, np.nan)).fillna(0.0)
    return df


def require_consecutive(mask: pd.Series, segment: pd.Series, k: int) -> pd.Series:
    """Mantém só sequências com pelo menos k amostras anômalas seguidas no mesmo segmento.

    Por quê: um único segundo fora do padrão costuma ser ruído do sensor.
    """
    run_id = (mask.ne(mask.shift()) | segment.ne(segment.shift())).cumsum()
    run_len = mask.groupby(run_id).transform("size")
    return mask & (run_len >= k)


def run_isolation_forest(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = cfg["isolation_forest"]
    df = build_features(df, cfg)
    df["if_score"] = np.nan
    df["if_bruto"] = False
    rows = []

    usable = df["em_producao"] & df["etapa_avaliada"]
    for step in sorted(df.loc[usable, "etapa"].unique()):
        is_step = usable & (df["etapa"] == step)
        train = is_step & (df["conjunto"] == "treino")
        model = IsolationForest(n_estimators=p["n_estimators"], max_samples=p["max_samples"],
                                random_state=p["random_state"], n_jobs=-1)
        model.fit(df.loc[train, FEATURES].to_numpy())

        # score_samples: quanto MENOR, mais anômalo.
        scores = model.score_samples(df.loc[is_step, FEATURES].to_numpy())
        threshold = float(np.quantile(scores[df.loc[is_step, "conjunto"].eq("treino").to_numpy()],
                                      p["quantil_limiar"]))
        df.loc[is_step, "if_score"] = scores
        df.loc[is_step, "if_bruto"] = scores < threshold
        rows.append({"etapa": step, "limiar_score": threshold})

    df["alarme_if"] = require_consecutive(df["if_bruto"], df["segmento"], p["min_consecutivas"])
    return df, pd.DataFrame(rows)
