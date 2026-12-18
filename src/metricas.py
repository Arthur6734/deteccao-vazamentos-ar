"""Métricas clássicas para os vazamentos simulados.

Por evento (matriz de confusão):
  - VP (verdadeiro positivo): vazamento simulado com pelo menos um alarme durante ele;
  - FN (falso negativo): vazamento simulado sem nenhum alarme;
  - FP (falso positivo): início de alarme fora de qualquer vazamento simulado.
  Precisão = VP / (VP + FP); recall = VP / (VP + FN); F1 = média harmônica.

Por amostra (independe do limiar):
  - AUC-ROC e AUC-PR da nota do detector, com positivos = segundos dentro de um
    vazamento simulado e negativos = segundos fora deles.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.rampas import time_blocks


def event_metrics(df: pd.DataFrame, alarm: pd.Series, starts: list, window_s: int) -> dict:
    t = df["timestamp"]
    tp = 0
    for s in starts:
        dt = (t - s).dt.total_seconds()
        if (alarm & (dt >= 0) & (dt < window_s)).any():
            tp += 1
    fn = len(starts) - tp
    new_block = time_blocks(df).ne(time_blocks(df).shift())
    onset = alarm & (~alarm.shift(fill_value=False) | new_block)
    fp = int((onset & (df["vazamento_id"] < 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = tp / (tp + fn) if (tp + fn) else np.nan
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    return {"vp": tp, "fn": fn, "fp": fp, "precisao": precision, "recall": recall, "f1": f1}


def auc_metrics(df: pd.DataFrame, score: pd.Series) -> dict:
    mask = (df["em_producao"] & df["etapa_avaliada"]).to_numpy()
    # positivos = segundos com vazamento ativo; segundos da janela sem vazamento ativo
    # (cenário B, fora da etapa sorteada) ficam de fora para não confundir a métrica
    keep = mask & ~((df["vazamento_id"] >= 0) & (df["vazamento_lpm"] <= 0)).to_numpy()
    y = (df["vazamento_lpm"] > 0).to_numpy()[keep]
    s = score.to_numpy(dtype=float)[keep]
    if np.isnan(s).all() or y.all() or not y.any():
        return {"auc_roc": np.nan, "auc_pr": np.nan}
    s = np.where(np.isnan(s), np.nanmin(s), s)   # sem nota (início da janela) = menos suspeito
    return {"auc_roc": roc_auc_score(y, s), "auc_pr": average_precision_score(y, s)}


def window_confusion(df: pd.DataFrame, alarm: pd.Series, window_min: int = 30,
                     min_prod_min: int = 10) -> dict:
    """Matriz de confusão completa por janelas de tempo (VP, FP, FN, VN).

    O teste é dividido em janelas de 30 min de relógio. Só entram janelas com
    pelo menos 10 min de produção avaliada. Janela positiva = tem vazamento
    simulado ativo; janela alarmada = o detector disparou nela.
    """
    usable = df["em_producao"] & df["etapa_avaliada"]
    w = df.loc[usable, ["timestamp", "vazamento_lpm"]].copy()
    w["alarme"] = alarm[usable].to_numpy()
    w["janela"] = w["timestamp"].dt.floor(f"{window_min}min")
    g = w.groupby("janela").agg(n=("timestamp", "size"), real=("vazamento_lpm", lambda x: (x > 0).any()),
                                pred=("alarme", "any"))
    g = g[g["n"] >= min_prod_min * 60]
    return {"vp_jan": int((g.real & g.pred).sum()), "fp_jan": int((~g.real & g.pred).sum()),
            "fn_jan": int((g.real & ~g.pred).sum()), "vn_jan": int((~g.real & ~g.pred).sum())}
