"""Autoencoder pequeno por etapa (rede neural que tenta reproduzir a própria entrada).

Ideia: a rede aprende, só com dados normais, a comprimir os atributos em
poucos números (o "gargalo") e a reconstruí-los. Em um comportamento
diferente do normal, a reconstrução sai pior: o erro de reconstrução é a nota.
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class StepAutoencoder:
    """Rede 7 -> 8 -> 3 -> 8 -> 7 (gargalo de 3 neurônios)."""

    def __init__(self, hidden=(8, 3, 8), max_train=20000, seed=42):
        self.hidden, self.max_train, self.seed = hidden, max_train, seed

    def fit(self, x: np.ndarray) -> "StepAutoencoder":
        rng = np.random.default_rng(self.seed)
        if len(x) > self.max_train:          # subamostra: treino mais rápido, mesmo padrão normal
            x = x[rng.choice(len(x), self.max_train, replace=False)]
        self.scaler = StandardScaler().fit(x)   # atributos na mesma escala
        xs = self.scaler.transform(x)
        self.net = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh",
                                max_iter=300, early_stopping=True, random_state=self.seed)
        self.net.fit(xs, xs)                 # entrada = saída desejada
        return self

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        """Mesma convenção do scikit-learn: quanto MENOR, mais anômalo (erro com sinal trocado)."""
        xs = self.scaler.transform(x)
        error = ((self.net.predict(xs) - xs) ** 2).mean(axis=1)
        return -error


def fit_ae_per_step(train: pd.DataFrame, feats: list) -> dict:
    return {step: StepAutoencoder().fit(g[feats].to_numpy()) for step, g in train.groupby("etapa")}
