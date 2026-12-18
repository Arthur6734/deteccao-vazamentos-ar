"""Demonstração: vazamentos simulados no período de teste.

Compara o alarme por limite da etapa (lógica do FB68 no CLP) com o
Isolation Forest, para vazamentos de vários tamanhos.

Uso (na raiz do repositório):
    python scripts/demo_vazamentos_simulados.py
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
from src.simulacao import (evaluate, fit_iforests, iforest_rule, iforest_scores, inject_leaks,  # noqa: E402
                           limit_rule, prepare_features, sample_leak_starts)

# ---------------- parâmetros da simulação (validar com o especialista) -------
LEAK_SIZES_LPM = [5, 10, 20]     # tamanho do vazamento (aumento de vazão)
LEAK_DURATION_S = 300            # cada vazamento dura 5 minutos
N_LEAKS = 30                     # vazamentos por cenário
MIN_GAP_S = 1800                 # 30 min entre vazamentos (não se sobrepõem)
SEEDS = [1, 2, 3]                # 3 sorteios diferentes, para ver a variação
SPC_K = 3.0                      # limite = mediana + 3 sigmas robustos (como o CSV do CLP)
SPC_K_GRID = [3, 4, 5, 6, 8, 10, 12]                     # limiares testados para o limite por etapa
IF_Q_GRID = [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]  # limiares testados para o Isolation Forest
IF_MIN_CONS = 4                  # mesmo tempo de confirmação do TON (4 s seguidos)

TABLES = ROOT / "reports" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))

    # Dados, etapas, segmentos, divisão e padrão normal (só treino)
    df = load_data(ROOT / cfg["dados"]["arquivo"], cfg)
    df, _ = add_step_label(df, cfg)
    df = add_running_flag_and_segments(df, cfg)
    df = add_split(df, cfg)
    base = fit_baseline(df, cfg)
    df = add_residual(df, base, cfg)

    # Limite superior por etapa: mediana + k * 1,4826 * MAD (mesma fórmula do script que gerou o CSV do CLP)
    sigma = 1.4826 * base.set_index("etapa")["mad_efetivo"]
    upper_limit = (base.set_index("etapa")["p50"] + SPC_K * sigma).round()  # o CLP usa INT
    print("Limite superior por etapa (L/min):", upper_limit[base.set_index("etapa")["avaliada"]].to_dict())

    # Isolation Forest treinado só no treino (dados reais, sem vazamento simulado)
    df = prepare_features(df, cfg)
    train = df[(df["conjunto"] == "treino") & df["em_producao"] & df["etapa_avaliada"]]
    models = fit_iforests(train, cfg)

    test_clean = df[df["conjunto"] == "teste"].copy()
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        starts = sample_leak_starts(test_clean, N_LEAKS, LEAK_DURATION_S, MIN_GAP_S, rng)
        # Tamanho 0 = mesmas janelas, SEM vazamento: mostra quanto se "acerta" por acaso.
        for size in [0] + LEAK_SIZES_LPM:
            test = inject_leaks(test_clean, starts, size, LEAK_DURATION_S)
            test = prepare_features(test, cfg)   # atributos recalculados com o vazamento
            scores = iforest_scores(test, models)
            # Varremos o limiar de cada método para comparar com o MESMO número de alarmes falsos.
            alarms = {}
            for k in SPC_K_GRID:
                ul = (base.set_index("etapa")["p50"] + k * sigma).round()
                alarms[("limite_etapa_clp", f"k={k}")] = limit_rule(test, ul)
            for q in IF_Q_GRID:
                alarms[("isolation_forest", f"q={q}")] = iforest_rule(test, scores, models, q, IF_MIN_CONS)
            for (method, param), alarm in alarms.items():
                r = evaluate(test, alarm, starts, LEAK_DURATION_S)
                rows.append({"semente": seed, "vazamento_lpm": size, "metodo": method,
                             "parametro": param, **r})

    detail = pd.DataFrame(rows)
    detail.to_csv(TABLES / "demo_vazamentos_detalhe.csv", sep=";", index=False)

    summary = (detail.groupby(["metodo", "parametro", "vazamento_lpm"])
               .agg(deteccao_pct=("taxa_deteccao_pct", "mean"),
                    deteccao_min_pct=("taxa_deteccao_pct", "min"),
                    deteccao_max_pct=("taxa_deteccao_pct", "max"),
                    atraso_mediano_s=("atraso_mediano_s", "mean"),
                    alarmes_fora_por_hora=("alarmes_fora_por_hora", "mean"))
               .round(1).reset_index())
    summary.to_csv(TABLES / "demo_vazamentos_resumo.csv", sep=";", index=False)

    # Tabela larga: uma linha por configuração; falsos/h medidos sem vazamento (tamanho 0)
    wide = summary.pivot_table(index=["metodo", "parametro"], columns="vazamento_lpm",
                               values="deteccao_pct").add_prefix("det_%_+")
    wide = wide.rename(columns={"det_%_+0": "acaso_%"})
    wide["falsos_por_hora"] = summary[summary["vazamento_lpm"] == 0].set_index(
        ["metodo", "parametro"])["alarmes_fora_por_hora"]
    wide = wide.sort_values(["metodo", "falsos_por_hora"]).round(1)
    wide.to_csv(TABLES / "demo_vazamentos_comparacao.csv", sep=";")
    pd.set_option("display.width", 160)
    print(wide.to_string())


if __name__ == "__main__":
    main()
