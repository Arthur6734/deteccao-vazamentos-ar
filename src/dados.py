"""Carregamento, rotulagem de etapa, filtros, segmentos contínuos e divisão cronológica."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_data(path: Path, cfg: dict) -> pd.DataFrame:
    """Lê o CSV (1 linha por segundo) e ordena pelo tempo."""
    d = cfg["dados"]
    df = pd.read_csv(path, sep=d["separador"], parse_dates=[d["coluna_tempo"]])
    df = df.sort_values(d["coluna_tempo"]).reset_index(drop=True)
    return df


def add_step_label(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Cria a coluna 'etapa' quando exatamente UMA etapa está ativa.

    Por quê: a máquina deveria estar em uma etapa por vez. Linhas com zero ou
    com várias etapas ativas são ambíguas e ficam sem rótulo (NaN).
    """
    step_cols = [c for c in df.columns if c.startswith(cfg["dados"]["prefixo_etapa"])]
    steps = df[step_cols].fillna(0)          # nulo na etapa = etapa não ativa
    active = steps.sum(axis=1)
    label = steps.idxmax(axis=1).where(active == 1)
    df = df.copy()
    df["etapa"] = label
    quality = {
        "linhas_total": len(df),
        "sem_etapa_ativa": int((active == 0).sum()),
        "etapas_conflitantes": int((active > 1).sum()),
    }
    return df, quality


def add_running_flag_and_segments(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Marca as amostras em produção e numera os segmentos contínuos.

    Segmento = trecho em que a linha está em produção, na MESMA etapa e sem
    buraco no tempo. As janelas móveis são calculadas dentro de cada segmento,
    para não misturar dias diferentes, paradas ou etapas diferentes.
    """
    d = cfg["dados"]
    t, v = d["coluna_tempo"], d["coluna_velocidade"]
    df = df.copy()
    df["em_producao"] = (df[v] >= cfg["filtros"]["velocidade_minima"]) & df["etapa"].notna()

    gap = df[t].diff().dt.total_seconds().ne(1)          # buraco no tempo
    step_change = df["etapa"].ne(df["etapa"].shift())     # mudou de etapa
    run_change = df["em_producao"].ne(df["em_producao"].shift())
    df["segmento"] = (gap | step_change | run_change).cumsum()
    return df


def add_split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Divide no tempo: 'treino' (passado), 'validacao' (opcional) e 'teste' (futuro)."""
    t = cfg["dados"]["coluna_tempo"]
    test_cut = pd.Timestamp(cfg["divisao"]["inicio_teste"])
    val_cut = pd.Timestamp(cfg["divisao"].get("inicio_validacao", test_cut))
    df = df.copy()
    df["conjunto"] = np.select([df[t] < val_cut, df[t] < test_cut], ["treino", "validacao"], "teste")
    return df
