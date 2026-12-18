"""Junta os resultados de todos os casos e gera a tabela-resumo do artigo.

Entrada: reports/tables/casos_detalhe_<caso>.csv (uma linha por cenário, caso,
semente e detector), gerados por scripts/experimento_casos.py.
Saídas: reports/tables/casos_detalhe.csv (todos os casos juntos) e
reports/tables/casos_resumo.csv (média ou soma dos 3 sorteios).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
CASES = ["jul_2025", "jan_2026", "nov_2026_b", "nov_2026_a", "jul_2026"]


def main() -> None:
    # Junta os arquivos de cada caso numa tabela só
    parts = [pd.read_csv(TABLES / f"casos_detalhe_{c}.csv", sep=";") for c in CASES]
    detail = pd.concat(parts, ignore_index=True)
    # 6 casas decimais e quebra de linha "\n": o arquivo sai igual no Windows e no Linux
    detail.to_csv(TABLES / "casos_detalhe.csv", sep=";", index=False,
                  float_format="%.6f", lineterminator="\n")

    # Porcentagens, tamanhos e tempos: média dos sorteios.
    # Contagens (VP, FN, FP e janelas): soma dos sorteios.
    g = detail.groupby(["cenario", "caso", "detector"], sort=False)
    summary = pd.DataFrame({
        "det_antes": g["detectados_antes_do_max_pct"].mean(),
        "det": g["detectados_pct"].mean(),
        "tam": g["tamanho_na_deteccao_lpm"].mean(),
        "antec": g["antecedencia_min"].mean(),
        "atraso": g["atraso_mediano_min"].mean(),
        "falsos_h": g["falsos_por_hora_teste"].mean(),
        "vp": g["vp"].sum(), "fn": g["fn"].sum(), "fp": g["fp"].sum(),
        "auc": g["auc_roc"].mean(),
        "vp_jan": g["vp_jan"].sum(), "fp_jan": g["fp_jan"].sum(),
        "fn_jan": g["fn_jan"].sum(), "vn_jan": g["vn_jan"].sum(),
    }).reset_index()

    # Precisão, recall e F1 calculados com as contagens somadas
    tp, fn, fp = summary["vp"], summary["fn"], summary["fp"]
    summary["precisao"] = (tp / (tp + fp)).fillna(0)
    summary["recall"] = tp / (tp + fn)
    pr, rc = summary["precisao"], summary["recall"]
    summary["f1"] = (2 * pr * rc / (pr + rc)).fillna(0)

    summary.round(3).to_csv(TABLES / "casos_resumo.csv", sep=";", index=False, lineterminator="\n")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
