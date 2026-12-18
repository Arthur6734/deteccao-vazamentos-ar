"""Executa o pipeline completo, do CSV bruto às tabelas de resultados.

Uso (na raiz do repositório):
    python scripts/executar_pipeline.py

Etapas:
 1. carrega os dados e rotula a etapa da máquina;
 2. marca as amostras em produção e os segmentos contínuos;
 3. divide em treino (passado) e teste (futuro);
 4. aprende o padrão normal por etapa (mediana e MAD) só no treino;
 5. aplica a regra MAD (a mesma do CLP) e o Isolation Forest;
 6. gera eventos e as tabelas de comparação em reports/tables/.
"""

import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite "from src import ..." rodando da raiz

from src.baseline import add_residual, fit_baseline  # noqa: E402
from src.dados import add_running_flag_and_segments, add_split, add_step_label, load_data  # noqa: E402
from src.eventos import mask_to_events, overlap_fraction  # noqa: E402
from src.isolation_forest import run_isolation_forest  # noqa: E402
from src.regra_mad import run_mad_rule  # noqa: E402

TABLES = ROOT / "reports" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def summarize(events: pd.DataFrame, alarm: pd.Series, df: pd.DataFrame, method: str) -> list[dict]:
    """Resume cada método por conjunto (treino/teste)."""
    rows = []
    for part in ["treino", "teste"]:
        in_part = df["conjunto"] == part
        prod_s = int((in_part & df["em_producao"] & df["etapa_avaliada"]).sum())
        ev = events[events["conjunto"] == part]
        rows.append({
            "metodo": method,
            "conjunto": part,
            "horas_producao": round(prod_s / 3600, 1),
            "eventos": len(ev),
            "eventos_por_hora_producao": round(len(ev) / (prod_s / 3600), 2) if prod_s else np.nan,
            "pct_tempo_em_alarme": round(100 * alarm[in_part].sum() / prod_s, 3) if prod_s else np.nan,
            "duracao_mediana_s": float(ev["duracao_s"].median()) if len(ev) else np.nan,
            "residuo_max_mediano_lpm": float(ev["residuo_max"].median()) if len(ev) else np.nan,
        })
    return rows


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    print(f"Python {platform.python_version()} | pandas {pd.__version__} | "
          f"numpy {np.__version__} | scikit-learn {sklearn.__version__}")

    # 1-3) dados, etapas, segmentos e divisão
    df = load_data(ROOT / cfg["dados"]["arquivo"], cfg)
    df, quality = add_step_label(df, cfg)
    df = add_running_flag_and_segments(df, cfg)
    df = add_split(df, cfg)
    print("Qualidade do rótulo de etapa:", quality)

    # 4) padrão normal (só treino)
    base = fit_baseline(df, cfg)
    df = add_residual(df, base, cfg)
    base.to_csv(TABLES / "baseline_por_etapa.csv", sep=";", index=False)

    # 5) métodos
    mad_alarm, mad_events = run_mad_rule(df, cfg)
    df["alarme_mad"] = mad_alarm["alarme_mad"].to_numpy()
    df, if_thresholds = run_isolation_forest(df, cfg)
    if_events = mask_to_events(df, "alarme_if", cfg)

    mad_events.to_csv(TABLES / "eventos_regra_mad.csv", sep=";", index=False)
    if_events.to_csv(TABLES / "eventos_isolation_forest.csv", sep=";", index=False)
    if_thresholds.to_csv(TABLES / "limiares_isolation_forest.csv", sep=";", index=False)

    # 6) resumo e concordância entre métodos (tolerância de 30 s)
    summary = pd.DataFrame(summarize(mad_events, df["alarme_mad"], df, "regra_mad")
                           + summarize(if_events, df["alarme_if"], df, "isolation_forest"))
    summary.to_csv(TABLES / "resumo_metodos.csv", sep=";", index=False)

    agree = []
    for part in ["treino", "teste"]:
        a = mad_events[mad_events["conjunto"] == part]
        b = if_events[if_events["conjunto"] == part]
        agree.append({"conjunto": part,
                      "pct_eventos_mad_vistos_pelo_if": round(100 * overlap_fraction(a, b, 30), 1),
                      "pct_eventos_if_vistos_pela_mad": round(100 * overlap_fraction(b, a, 30), 1)})
    agree = pd.DataFrame(agree)
    agree.to_csv(TABLES / "concordancia_metodos.csv", sep=";", index=False)

    pd.set_option("display.width", 160)
    print("\nBaseline por etapa (treino):\n", base.to_string(index=False))
    print("\nResumo dos métodos:\n", summary.to_string(index=False))
    print("\nConcordância:\n", agree.to_string(index=False))


if __name__ == "__main__":
    main()
