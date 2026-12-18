"""Local Outlier Factor (LOF) por etapa, treinado só com dados de treino.

O LOF compara a densidade local de cada ponto com a dos seus vizinhos:
pontos em regiões bem menos densas que a vizinhança recebem nota alta.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_lof_per_step(train: pd.DataFrame, feats: list, n_neighbors: int = 20,
                     max_train: int = 5000, seed: int = 42) -> dict:
    """Um LOF por etapa.

    - novelty=True: o modelo aprende o normal no treino e depois dá nota a dados novos.
    - Subamostra de até 5.000 pontos por etapa: o LOF compara cada ponto com
      vizinhos, e com centenas de milhares de pontos ficaria lento demais.
    - StandardScaler: o LOF usa distâncias, então os atributos precisam estar
      na mesma escala.
    """
    models = {}
    rng = np.random.default_rng(seed)
    for step, g in train.groupby("etapa"):
        x = g[feats].to_numpy()
        if len(x) > max_train:
            x = x[rng.choice(len(x), max_train, replace=False)]
        model = make_pipeline(StandardScaler(),
                              LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True))
        models[step] = model.fit(x)
    return models
