"""Gera as figuras do artigo a partir dos resultados congelados.

Figura 1: exemplo de vazamento simulado em rampa (caso jul/2025, sorteio 1)
          com a vazão lida, o piso de 10 min e o limiar escolhido na validação.
Figura 2: % de vazamentos detectados antes de +20 L/min, por caso e detector.

Uso (na raiz do repositório):
    python scripts/figuras_artigo.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import experimento_casos as E  # noqa: E402
from src.baseline import add_residual, fit_baseline  # noqa: E402
from src.casos import CASES, add_adaptive_reference, inject_ramps_with_cutoff  # noqa: E402
from src.rampas import alarms_from_scores, all_features, calibrate, sample_ramp_starts  # noqa: E402

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, TEXT, TEXT2 = "#257de0", "#f47230", "#00b894", "#b0b0b0", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 10})


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#ececec", lw=0.8)


def figure_example(cfg):
    case = next(c for c in CASES if c["caso"] == "jul_2025")
    df = E.prepare(case, cfg)
    base = fit_baseline(df, cfg)
    df = add_adaptive_reference(all_features(add_residual(df, base, cfg), cfg))
    val = df[df["conjunto"] == "validacao"]
    thr = calibrate(val, val["piso_600s"], E.TARGET_FALSE_PER_H)

    clean = df[df["conjunto"] == "teste"].copy()
    starts = sample_ramp_starts(clean, E.N_LEAKS, E.RAMP_S + E.HOLD_S, E.MIN_PROD_FRAC, np.random.default_rng(1))
    test = add_adaptive_reference(all_features(
        inject_ramps_with_cutoff(clean, starts, E.MAX_LPM, E.RAMP_S, E.HOLD_S), cfg))
    alarm = alarms_from_scores(test, test["piso_600s"], thr)

    s0 = starts[0]
    win = (test["timestamp"] >= s0 - pd.Timedelta(minutes=30)) & (test["timestamp"] < s0 + pd.Timedelta(hours=2, minutes=30))
    w, c = test[win], clean[win]
    first = w.loc[alarm[win], "timestamp"].min()

    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=200)
    ax.axvspan(s0, pd.Timestamp(s0) + pd.Timedelta(seconds=E.RAMP_S + E.HOLD_S), color="#e6f0fb", lw=0, label="Período do vazamento simulado")
    ax.plot(w["timestamp"], w["vazamento_lpm"], color=TEXT2, lw=1, ls=":", label="Tamanho do vazamento simulado")
    ax.plot(w["timestamp"], w["piso_600s"], color=BLUE, lw=1.6, label="Piso de 10 min (acima do normal)")
    ax.axhline(thr, color=TEXT, lw=1, ls="--", label=f"Limiar = {thr:.0f} L/min (validação)")
    if pd.notna(first):
        ax.axvline(first, color=ORANGE, lw=1.4, label="Primeiro alarme")
    ax.set_ylim(-5, 26)
    ax.set_ylabel("L/min acima do normal da etapa")
    ax.set_xlabel("Horário (dia de teste do caso A)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_exemplo_vazamento.png")
    plt.close(fig)
    size = min((first - s0).total_seconds() / E.RAMP_S, 1) * E.MAX_LPM if pd.notna(first) else np.nan
    print(f"Figura 1: limiar={thr:.1f} L/min; alarme {first} -> vazamento de {size:.1f} L/min")


def figure_results():
    s = pd.read_csv(ROOT / "reports" / "tables" / "casos_resumo.csv", sep=";")
    cases = ["jul_2025", "jan_2026", "nov_2026_b", "nov_2026_a", "jul_2026"]
    labels = ["Caso A\njul/2025", "Caso B\njan/2026", "Caso C\n16–30/11/2026", "Caso D\n01–15/11/2026", "Caso E\njul/2026"]
    dets = [("limite_etapa", "Limite por etapa (CEP)", GRAY),
            ("isolation_forest", "Isolation Forest", ORANGE),
            ("lof", "LOF", AQUA),
            ("piso_10min", "Piso de 10 min", BLUE)]
    x = np.arange(len(cases))
    width = 0.2
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=200)
    for i, (d, name, color) in enumerate(dets):
        vals = [s[(s.caso == c) & (s.detector == d)]["antes_pct"].iloc[0] for c in cases]
        bars = ax.bar(x + (i - 1.5) * width, vals, width - 0.02, color=color, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=6, color=TEXT)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Detectados antes de +20 L/min (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_deteccao_por_caso.png")
    plt.close(fig)
    print("Figura 2 salva")


def figure_regimes(cfg):
    """Trechos de 15 min com a linha produzindo: base estável (A), base alta (C) e base abaixo do corte (E)."""
    from src.dados import load_data
    picks = [("data/raw/vazao_ar_desbobinador.csv.gz", "2025-07-10 10:00", "Caso A (base estável, ~51 L/min)"),
             ("data/raw/vazao_ar_desbobinador_2026-11.csv.gz", "2026-11-18 10:00", "Caso C (base alta, ~93 L/min)"),
             ("data/raw/vazao_ar_desbobinador_2026-07.csv.gz", "2026-07-02 10:00", "Caso E (base abaixo do corte de 25 L/min)")]
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 5.4), dpi=200, sharey=True)
    for ax, (path, t0, title) in zip(axes, picks):
        df = load_data(ROOT / path, cfg)
        t0 = pd.Timestamp(t0)
        w = df[(df["timestamp"] >= t0) & (df["timestamp"] < t0 + pd.Timedelta(minutes=15))]
        assert (w["velocidade_linha_m_min"] >= 250).mean() > 0.95, title
        minutes = (w["timestamp"] - t0).dt.total_seconds() / 60
        ax.plot(minutes, w["vazao_ar_lpm"], color=BLUE, lw=0.9)
        ax.axhline(25, color=TEXT2, lw=0.8, ls=":")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylim(-5, 160)
        style(ax)
    axes[0].text(14.9, 28, "corte do sensor (25 L/min)", ha="right", fontsize=7, color=TEXT2)
    axes[1].set_ylabel("Vazão de ar (L/min)")
    axes[-1].set_xlabel("Minutos")
    fig.tight_layout()
    fig.savefig(FIG / "fig0_sinal_por_regime.png")
    plt.close(fig)
    print("Figura do sinal por regime salva")


CASES_ORDER = ["jul_2025", "jan_2026", "nov_2026_b", "nov_2026_a", "jul_2026"]
CASE_LABELS = ["Caso A", "Caso B", "Caso C", "Caso D", "Caso E"]
# Cores em ordem fixa (paleta validada para daltonismo); o piso, foco do artigo, no slot 1
MAIN_DETECTORS = [("piso_10min", "Piso de 10 min", "#257de0"),
                  ("regra_clp", "Regra do CLP (DB58)", "#f47230"),
                  ("autoencoder", "Autoencoder", "#00b894"),
                  ("lof", "LOF", "#f2a600"),
                  ("isolation_forest", "Isolation Forest", "#ee7fac")]


def figure_f1():
    """F1 por evento, por caso e detector, nos cenários A e B (dois painéis com a mesma escala)."""
    s = pd.read_csv(ROOT / "reports" / "tables" / "casos_resumo.csv", sep=";")
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.6), dpi=200, sharey=True)
    x = np.arange(len(CASES_ORDER))
    width = 0.16
    for ax, cen, title in zip(axes, ["A", "B"], ["(a) Cenário A: vazamento contínuo crescente (0 a 20 L/min em 2 h)",
                                                 "(b) Cenário B: vazamento abrupto de 50 L/min em uma etapa"]):
        for i, (d, name, color) in enumerate(MAIN_DETECTORS):
            vals = [s[(s.cenario == cen) & (s.caso == c) & (s.detector == d)]["f1"].iloc[0] for c in CASES_ORDER]
            ax.bar(x + (i - 2) * width, vals, width - 0.02, color=color, label=name)
        ax.set_xticks(x, CASE_LABELS, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("F1 por evento")
        ax.set_title(title, loc="left", fontsize=9)
        style(ax)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    fig.tight_layout()
    fig.savefig(FIG / "fig3_f1_por_caso.png")
    plt.close(fig)
    print("Figura F1 salva")


def figure_confusion():
    """Matrizes de confusão por janelas de 30 min (soma dos 5 casos e 3 sorteios)."""
    s = pd.read_csv(ROOT / "reports" / "tables" / "casos_resumo.csv", sep=";")
    dets = [("regra_clp", "Regra do CLP (DB58)"), ("autoencoder", "Autoencoder"), ("piso_10min", "Piso de 10 min")]
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.0), dpi=200)
    for r, cen in enumerate(["A", "B"]):
        for c, (d, name) in enumerate(dets):
            t = s[(s.cenario == cen) & (s.detector == d)][["vp_jan", "fn_jan", "fp_jan", "vn_jan"]].sum()
            m = np.array([[t.vp_jan, t.fn_jan], [t.fp_jan, t.vn_jan]])
            share = m / m.sum(axis=1, keepdims=True)          # cor = fração da linha (classe real)
            ax = axes[r, c]
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{int(m[i, j])}\n({100 * share[i, j]:.0f}%)", ha="center", va="center",
                            fontsize=8, color="white" if share[i, j] > 0.6 else TEXT)
            ax.set_xticks([0, 1], ["Alarme", "Sem alarme"], fontsize=7)
            ax.set_yticks([0, 1], ["Com vaz.", "Sem vaz."], fontsize=7)
            ax.set_title(f"Cenário {cen} — {name}", fontsize=8)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == 0:
                ax.set_ylabel("Real", fontsize=8)
            if r == 1:
                ax.set_xlabel("Detector", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_matrizes_confusao.png")
    plt.close(fig)
    print("Figura matrizes salva")


if __name__ == "__main__":
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    figure_regimes(cfg)
    figure_example(cfg)
    figure_f1()
    figure_confusion()
