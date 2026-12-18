"""Converte a exportação do sistema de coleta (formato longo) para o formato largo do projeto.

Formato da exportação (uma pasta por período):
    taginfo.csv          -> Id;TagName;Description;Unit;Type   (1 linha por variável)
    tagdata (N).csv      -> TagId;Timestamp;Value              (1 linha por variável por segundo)
    timeinterval.csv     -> From;To

Formato de saída (igual ao arquivo de julho/2025, antes da anonimização):
    Timestamp;Compressed air flow;Line: Speed actual;<nome da etapa 1>;...;<nome da etapa 12>
    (1 linha por segundo, 1 coluna por variável)

Os nomes das colunas vêm da coluna 'Description' do taginfo.csv. O 'TagName'
(que identifica a planta e a linha) NÃO é usado na saída.

Uso:
    python scripts/converter_exportacao.py <pasta_da_exportacao> <arquivo_saida.csv.gz>
"""

import sys
from pathlib import Path

import pandas as pd


def read_tag_files(folder: Path) -> tuple[dict, dict]:
    """Lê todos os tagdata (N).csv e junta os pedaços de cada variável."""
    info = pd.read_csv(folder / "taginfo.csv", sep=";")
    names = dict(zip(info["Id"], info["Description"]))

    pieces: dict[int, list[pd.Series]] = {}
    for f in sorted(folder.glob("tagdata*.csv")):
        part = pd.read_csv(f, sep=";", dtype={"TagId": "int64", "Value": "float64"})
        if part.empty:  # a exportação gera um arquivo final só com cabeçalho
            continue
        part["Timestamp"] = pd.to_datetime(part["Timestamp"], format="%Y-%m-%d %H:%M:%S.%f")
        for tag_id, g in part.groupby("TagId"):
            pieces.setdefault(tag_id, []).append(g.set_index("Timestamp")["Value"])

    report = {}
    series = {}
    for tag_id, chunks in pieces.items():
        s = pd.concat(chunks).sort_index()
        dup = int(s.index.duplicated().sum())          # pedaços podem se sobrepor na emenda
        s = s[~s.index.duplicated(keep="first")]
        series[names[tag_id]] = s
        report[names[tag_id]] = {"linhas": len(s), "duplicadas_removidas": dup,
                                 "inicio": s.index.min(), "fim": s.index.max()}
    return series, report


def to_wide(series: dict) -> pd.DataFrame:
    """Coloca todas as variáveis lado a lado, alinhadas pelo horário."""
    wide = pd.DataFrame(series)          # alinha pelo índice (Timestamp); falta vira NaN
    wide.index.name = "Timestamp"
    return wide.sort_index().reset_index()


def main() -> None:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    series, report = read_tag_files(folder)
    for name, r in report.items():
        print(f"{name:40s} {r['linhas']:>9d} linhas  dup={r['duplicadas_removidas']}  "
              f"{r['inicio']} -> {r['fim']}")
    wide = to_wide(series)
    wide.to_csv(out, sep=";", index=False, compression="gzip")
    print("Saída:", out, wide.shape)


if __name__ == "__main__":
    main()
