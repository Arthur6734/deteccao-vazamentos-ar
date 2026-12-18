"""Experimento: vazamentos que crescem aos poucos (0 -> +20 L/min).

Treino: aprende o normal (mediana/MAD por etapa e os Isolation Forests).
Validação: escolhe o limiar de cada detector para uma meta de alarmes falsos.
Teste: injeta vazamentos em rampa e mede tamanho e antecedência da detecção.

Uso (na raiz do repositório):
    python scripts/experimento_rampas.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import add_residual, fit_baseline  # noqa: E402
from src.dados import add_running_flag_and_segments, add_split, add_step_label, load_data  # noqa: E402
from src.isolation_forest import FEATURES  # noqa: E402
from src.rampas import (FEATURES_PISO, alarms_from_scores, all_features, calibrate, detector_scores,  # noqa: E402
                        evaluate_ramps, false_alarms_per_hour, fit_iforest_per_step, inject_ramps,
                        sample_ramp_starts)

# --------------- parâmetros (validados com o especialista do processo) -------
MAX_LPM = 20                      # tamanho que o vazamento atinge (crítico)
RAMPS_S = [30 * 60, 2 * 3600]     # vazamento leva 30 min ou 2 h para chegar a +20 L/min
HOLD_S = 15 * 60                  # depois fica 15 min no máximo
N_LEAKS = 12                      # vazamentos por sorteio
SEEDS = [1, 2, 3]
MIN_PROD_FRAC = 0.7               # janela precisa ter >= 70% do tempo em produção
TARGET_FALSE_PER_H = 1 / 8        # meta: no máximo 1 alarme falso por turno de 8 h

TABLES = ROOT / "reports" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    df = load_data(ROOT / cfg["dados"]["arquivo"], cfg)
    df, _ = add_step_label(df, cfg)
    df = add_running_flag_and_segments(df, cfg)
    df = add_split(df, cfg)
    base = fit_baseline(df, cfg)            # só treino
    df = add_residual(df, base, cfg)
    df = all_features(df, cfg)

    usable = df["em_producao"] & df["etapa_avaliada"]
    train = df[(df["conjunto"] == "treino") & usable]
    models = {
        "isolation_forest": (fit_iforest_per_step(train, FEATURES, cfg), FEATURES),
        "isolation_forest_com_piso": (fit_iforest_per_step(train, FEATURES_PISO, cfg), FEATURES_PISO),
    }

    # 1) Limiares escolhidos na VALIDAÇÃO (dia sem vazamento simulado)
    val = df[df["conjunto"] == "validacao"]
    val_scores = detector_scores(val, models)
    thresholds = {d: calibrate(val, val_scores[d], TARGET_FALSE_PER_H) for d in val_scores.columns}
    print("Limiares (escolhidos na validação):", {k: round(v, 3) for k, v in thresholds.items()})

    # 2) Alarmes falsos no TESTE limpo (sem vazamento simulado)
    test_clean = df[df["conjunto"] == "teste"].copy()
    clean_scores = detector_scores(test_clean, models)
    false_h = {d: false_alarms_per_hour(test_clean, alarms_from_scores(test_clean, clean_scores[d], thr))
               for d, thr in thresholds.items()}

    # 3) Vazamentos em rampa no TESTE
    rows = []
    for ramp in RAMPS_S:
        for seed in SEEDS:
            starts = sample_ramp_starts(test_clean, N_LEAKS, ramp + HOLD_S, MIN_PROD_FRAC,
                                        np.random.default_rng(seed))
            test = all_features(inject_ramps(test_clean, starts, MAX_LPM, ramp, HOLD_S), cfg)
            scores = detector_scores(test, models)
            for d, thr in thresholds.items():
                r = evaluate_ramps(test, alarms_from_scores(test, scores[d], thr), starts, ramp, HOLD_S, MAX_LPM)
                rows.append({"rampa_min": ramp // 60, "semente": seed, "detector": d, **r})

    detail = pd.DataFrame(rows)
    detail.to_csv(TABLES / "rampas_detalhe.csv", sep=";", index=False)
    summary = (detail.groupby(["rampa_min", "detector"])
               .agg(vazamentos=("vazamentos", "sum"),
                    detectados_pct=("detectados_pct", "mean"),
                    antes_do_max_pct=("detectados_antes_do_max_pct", "mean"),
                    tamanho_na_deteccao_lpm=("tamanho_na_deteccao_lpm", "mean"),
                    antecedencia_min=("antecedencia_min", "mean"))
               .reset_index())
    summary["falsos_por_hora_teste"] = summary["detector"].map(false_h)
    summary = summary.round(2)
    summary.to_csv(TABLES / "rampas_resumo.csv", sep=";", index=False)
    pd.set_option("display.width", 180)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
