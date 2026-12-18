"""Figura de exemplo: um vazamento simulado de +10 L/min e a reação de cada método.

Uso (na raiz do repositório):
    python scripts/figura_exemplo_vazamento.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import add_residual, fit_baseline  # noqa: E402
from src.dados import add_running_flag_and_segments, add_split, add_step_label, load_data  # noqa: E402
from src.simulacao import (fit_iforests, iforest_rule, iforest_scores, inject_leaks,  # noqa: E402
                           limit_rule, prepare_features, sample_leak_starts)

LEAK_LPM, DURATION_S = 10, 300
K, Q = 5, 0.01                     # pontos de operação com ~1,5-2 alarmes falsos por hora
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b0b0b0"
TEXT, TEXT2 = "#191919", "#666666"


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    df = load_data(ROOT / cfg["dados"]["arquivo"], cfg)
    df, _ = add_step_label(df, cfg)
    df = add_running_flag_and_segments(df, cfg)
    df = add_split(df, cfg)
    base = fit_baseline(df, cfg)
    df = add_residual(df, base, cfg)
    df = prepare_features(df, cfg)
    models = fit_iforests(df[(df["conjunto"] == "treino") & df["em_producao"] & df["etapa_avaliada"]], cfg)
    b = base.set_index("etapa")
    upper = (b["p50"] + K * 1.4826 * b["mad_efetivo"]).round()

    clean = df[df["conjunto"] == "teste"].copy()
    starts = sample_leak_starts(clean, 30, DURATION_S, 1800, np.random.default_rng(1))
    test = prepare_features(inject_leaks(clean, starts, LEAK_LPM, DURATION_S), cfg)
    a_lim = limit_rule(test, upper)
    a_if = iforest_rule(test, iforest_scores(test, models), models, Q, 4)

    # Escolhe um vazamento típico na etapa mais comum (etapa_03)
    pick = pd.Timestamp(next(s for s in starts if test.loc[test["timestamp"] == s, "etapa"].iloc[0] == "etapa_03"))
    win = (test["timestamp"] >= pick - pd.Timedelta(minutes=10)) & (test["timestamp"] < pick + pd.Timedelta(minutes=15))
    w, c = test[win], clean[win]
    tmin = (w["timestamp"] - pick).dt.total_seconds() / 60

    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    ax.axvspan(0, DURATION_S / 60, color="#cce3fd", alpha=0.6, lw=0, label="Vazamento simulado (+10 L/min)")
    ax.plot(tmin, c["vazao_ar_lpm"], color=GRAY, lw=1, label="Vazão real (sem vazamento)")
    ax.plot(tmin, w["vazao_ar_lpm"], color=BLUE, lw=1.4, label="Vazão com vazamento simulado")
    ax.axhline(upper["etapa_03"], color=TEXT2, lw=1, ls="--")
    ax.text(tmin.min(), upper["etapa_03"] + 1, f"limite da etapa = {upper['etapa_03']:.0f} L/min", color=TEXT2, fontsize=8)

    ymin = 30
    for y, alarm, color, name in [(ymin + 4, a_lim[win], ORANGE, "Alarme por limite da etapa"),
                                  (ymin + 1, a_if[win], AQUA, "Alarme do Isolation Forest")]:
        ax.scatter(tmin[alarm.to_numpy()], np.full(alarm.sum(), y), marker="|", s=80, color=color, label=name)

    ax.set_ylim(ymin - 1, max(90, w["vazao_ar_lpm"].max() + 5))
    ax.set_xlabel("Minutos em relação ao início do vazamento", color=TEXT)
    ax.set_ylabel("Vazão de ar (L/min)", color=TEXT)
    ax.set_title("Exemplo de vazamento simulado no período de teste", color=TEXT, loc="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    fig.tight_layout()
    out = ROOT / "reports" / "figures" / "exemplo_vazamento_simulado.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("Figura salva:", out)


if __name__ == "__main__":
    main()
