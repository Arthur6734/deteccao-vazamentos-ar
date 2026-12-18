"""Experimento principal: vazamentos simulados em 5 casos (períodos) reais.

Para cada caso:
  1. divide por horas de produção: 50% treino, 15% validação, 35% teste;
  2. aprende o normal no treino (mediana/MAD por etapa; Isolation Forest, LOF e autoencoder);
  3. escolhe o limiar de cada detector na validação (meta: 1 alarme falso por 8 h);
     a regra do CLP usa os limites fixos do DB58 (sem recalibração);
  4. injeta vazamentos no teste, respeitando o corte de 25 L/min do sensor:
     - cenário A: vazamento contínuo que cresce de 0 a 20 L/min em 2 h (todas as etapas);
     - cenário B: vazamento abrupto de 50 L/min só quando uma etapa sorteada está ativa;
  5. mede detecção, antecedência/atraso, alarmes falsos, precisão/recall/F1, AUC-ROC
     e a matriz de confusão por janelas de 30 min.

Uso (na raiz do repositório):
    python scripts/experimento_casos.py [caso ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autoencoder import fit_ae_per_step  # noqa: E402
from src.baseline import add_residual, fit_baseline  # noqa: E402
from src.casos import CASES, add_adaptive_reference, inject_ramps_with_cutoff, split_by_production_hours  # noqa: E402
from src.cenario_b import evaluate_step_leaks, inject_step_leaks, sample_step_leaks  # noqa: E402
from src.dados import add_running_flag_and_segments, add_step_label, load_data  # noqa: E402
from src.isolation_forest import FEATURES  # noqa: E402
from src.lof import fit_lof_per_step  # noqa: E402
from src.metricas import auc_metrics, event_metrics, window_confusion  # noqa: E402
from src.rampas import (FEATURES_PISO, alarms_from_scores, all_features, calibrate, detector_scores,  # noqa: E402
                        evaluate_ramps, false_alarms_per_hour, fit_iforest_per_step, sample_ramp_starts)

# Cenário A
MAX_LPM, RAMP_S, HOLD_S = 20, 2 * 3600, 15 * 60
# Cenário B
STEP_LEAK_LPM, STEP_WINDOW_S, MIN_ACTIVE_S = 50, 3600, 60
N_LEAKS, SEEDS, MIN_PROD_FRAC = 12, [1, 2, 3], 0.7
TARGET_FALSE_PER_H = 1 / 8
TRAIN_FRAC, VAL_FRAC = 0.50, 0.15
DETECTORS = ["regra_clp", "limite_etapa", "piso_10min", "piso_10min_adaptativo", "isolation_forest",
             "isolation_forest_com_piso", "lof", "autoencoder"]
PLC_LIMITS = pd.read_csv(ROOT / "config" / "limites_clp.csv", sep=";").set_index("etapa")["limite_db58"]

TABLES = ROOT / "reports" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def scores_all(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    s = detector_scores(df, models)
    s["piso_10min_adaptativo"] = df["piso_10min_adaptativo"]
    s["regra_clp"] = df["vazao_ar_lpm"] - df["etapa"].map(PLC_LIMITS)   # > 0: acima do limite do CLP
    return s[DETECTORS]


def prepare(case: dict, cfg: dict) -> pd.DataFrame:
    df = load_data(ROOT / case["arquivo"], cfg)
    if case["inicio"]:
        df = df[(df["timestamp"] >= case["inicio"]) & (df["timestamp"] < case["fim"])].reset_index(drop=True)
    df, _ = add_step_label(df, cfg)
    df = add_running_flag_and_segments(df, cfg)
    df["vazao_ar_lpm"] = df["vazao_ar_lpm"].ffill()   # poucos nulos isolados: repete o último valor
    # Economia de memória: os detectores só usam amostras com a linha produzindo.
    # Os segmentos já foram numerados com a tabela completa, então as paradas
    # continuam quebrando as janelas móveis.
    keep = ["timestamp", "vazao_ar_lpm", "velocidade_linha_m_min", "etapa", "em_producao", "segmento"]
    df = df.loc[df["em_producao"], keep].reset_index(drop=True)
    return split_by_production_hours(df, TRAIN_FRAC, VAL_FRAC)


def run_case(case: dict, cfg: dict) -> tuple[list, dict]:
    df = prepare(case, cfg)
    base = fit_baseline(df, cfg)
    df = add_residual(df, base, cfg)
    df = add_adaptive_reference(all_features(df, cfg))

    usable = df["em_producao"] & df["etapa_avaliada"]
    train = df[(df["conjunto"] == "treino") & usable]
    models = {"isolation_forest": (fit_iforest_per_step(train, FEATURES, cfg), FEATURES),
              "isolation_forest_com_piso": (fit_iforest_per_step(train, FEATURES_PISO, cfg), FEATURES_PISO),
              # LOF e autoencoder com os mesmos atributos do Isolation Forest com piso
              "lof": (fit_lof_per_step(train, FEATURES_PISO), FEATURES_PISO),
              "autoencoder": (fit_ae_per_step(train, FEATURES_PISO), FEATURES_PISO)}

    val = df[df["conjunto"] == "validacao"]
    thresholds = {d: calibrate(val, sc, TARGET_FALSE_PER_H) for d, sc in scores_all(val, models).items()}
    thresholds["regra_clp"] = 0.0   # limites fixos do CLP: alarme quando vazão > limite (sem recalibrar)

    test_clean = df[df["conjunto"] == "teste"].copy()
    clean_scores = scores_all(test_clean, models)
    false_h = {d: false_alarms_per_hour(test_clean, alarms_from_scores(test_clean, clean_scores[d], thr))
               for d, thr in thresholds.items()}

    info = {"caso": case["caso"],
            "horas_treino": round(train.shape[0] / 3600, 1),
            "horas_teste": round((test_clean["em_producao"] & test_clean["etapa_avaliada"]).sum() / 3600, 1),
            "base_mediana_treino_lpm": float(train["vazao_ar_lpm"].median()),
            "pct_leituras_zero_teste": round(100 * (test_clean.loc[test_clean["em_producao"], "vazao_ar_lpm"] == 0).mean(), 1)}

    rows = []
    for seed in SEEDS:
        # ---------------- cenário A: rampa contínua (mesmo sorteio das versões anteriores)
        starts = sample_ramp_starts(test_clean, N_LEAKS, RAMP_S + HOLD_S, MIN_PROD_FRAC, np.random.default_rng(seed))
        test = add_adaptive_reference(all_features(
            inject_ramps_with_cutoff(test_clean, starts, MAX_LPM, RAMP_S, HOLD_S), cfg))
        sc = scores_all(test, models)
        for d, thr in thresholds.items():
            alarm = alarms_from_scores(test, sc[d], thr)
            r = evaluate_ramps(test, alarm, starts, RAMP_S, HOLD_S, MAX_LPM)
            r.update(event_metrics(test, alarm, starts, RAMP_S + HOLD_S))
            r.update(auc_metrics(test, sc[d]))
            r.update(window_confusion(test, alarm))
            rows.append({"cenario": "A", "caso": case["caso"], "semente": seed, "detector": d,
                         "falsos_por_hora_teste": false_h[d], **r})
        # ---------------- cenário B: degrau numa etapa sorteada (sorteio independente)
        leaks = sample_step_leaks(test_clean, N_LEAKS, STEP_WINDOW_S, MIN_ACTIVE_S,
                                  np.random.default_rng(1000 + seed))
        test = add_adaptive_reference(all_features(
            inject_step_leaks(test_clean, leaks, STEP_LEAK_LPM, STEP_WINDOW_S), cfg))
        sc = scores_all(test, models)
        starts_b = [s for s, _ in leaks]
        for d, thr in thresholds.items():
            alarm = alarms_from_scores(test, sc[d], thr)
            r = evaluate_step_leaks(test, alarm, leaks, STEP_WINDOW_S)
            r.update(event_metrics(test, alarm, starts_b, STEP_WINDOW_S))
            r.update(auc_metrics(test, sc[d]))
            r.update(window_confusion(test, alarm))
            r["etapas_sorteadas"] = ",".join(e for _, e in leaks)
            rows.append({"cenario": "B", "caso": case["caso"], "semente": seed, "detector": d,
                         "falsos_por_hora_teste": false_h[d], **r})
    return rows, info


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    only = sys.argv[1:]  # opcional: rodar só alguns casos
    all_rows, infos = [], []
    for case in CASES:
        if only and case["caso"] not in only:
            continue
        rows, info = run_case(case, cfg)
        all_rows += rows
        infos.append(info)
        print(info, flush=True)
    tag = "_".join(only) if only else "todos"
    # 6 casas decimais e quebra de linha "\n": o arquivo sai igual no Windows e no Linux
    # (diferenças minúsculas de arredondamento entre sistemas não aparecem)
    pd.DataFrame(all_rows).to_csv(TABLES / f"casos_detalhe_{tag}.csv", sep=";", index=False,
                                  float_format="%.6f", lineterminator="\n")
    pd.DataFrame(infos).to_csv(TABLES / f"casos_info_{tag}.csv", sep=";", index=False,
                               lineterminator="\n")


if __name__ == "__main__":
    main()
