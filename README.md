# Detecção de vazamentos de ar comprimido em um desbobinador

Projeto piloto do Projeto Integrador da Especialização em Ciência de Dados (UTFPR).
O objetivo é comparar detectores não supervisionados de vazamentos de ar comprimido
em um desbobinador de bobinas de filme de alumínio. O equipamento e a empresa não são
identificados; as etapas da máquina foram renomeadas para `etapa_01` a `etapa_12`.

## Dados

Arquivos em `data/raw/` (separador `;`, 1 amostra por segundo, anonimizados):

| Arquivo | Casos |
|---|---|
| `vazao_ar_desbobinador.csv.gz` | A — 08 a 19/07/2025 |
| `vazao_ar_desbobinador_2026-01.csv.gz` | B — 06/01 a 06/02/2026 |
| `vazao_ar_desbobinador_2026-11.csv.gz` | C — 16 a 30/11/2026; D — 01 a 15/11/2026 |
| `vazao_ar_desbobinador_2026-07.csv.gz` | E — 01 a 30/07/2026 |

| Coluna | Descrição |
|---|---|
| `timestamp` | data e hora |
| `vazao_ar_lpm` | vazão de ar comprimido (L/min, valores inteiros; o sensor lê 0 abaixo de 25 L/min) |
| `velocidade_linha_m_min` | velocidade da linha (m/min) |
| `etapa_01` … `etapa_12` | etapa ativa da sequência da máquina (0/1) |

A base não tem rótulos de vazamento. Por isso, os detectores são avaliados com
**vazamentos simulados** somados à vazão real do período de teste.

## Método (resumo)

- **Filtro de produção:** velocidade ≥ 250 m/min e exatamente uma etapa ativa.
- **Divisão cronológica por caso:** 50% das horas de produção para treino, 15% para
  validação (escolha dos limiares) e 35% para teste.
- **Resíduo:** vazão menos a mediana da etapa no treino (sem corte de outliers).
- **Alarme:** nota acima do limiar por 4 segundos seguidos (equivale ao temporizador
  de 3 s do CLP). Limiar escolhido na validação para no máximo 1 alarme falso por
  turno de 8 h.
- **Detectores comparados (8):** regra do CLP (limites fixos por etapa,
  `config/limites_clp.csv`), limite por etapa (CEP: resíduo/MAD), Isolation Forest,
  Isolation Forest com piso, LOF, autoencoder (MLP 8-3-8), piso de 10 min (mediana
  móvel do resíduo) e piso de 10 min adaptativo.
- **Cenário A:** vazamento que cresce de 0 a 20 L/min em 2 h.
- **Cenário B:** vazamento abrupto de 50 L/min enquanto uma etapa sorteada está ativa.
- 12 vazamentos por caso e cenário, em 3 sorteios (sementes fixas).
- **Métricas:** % detectados, tamanho no aviso, antecedência/atraso, alarmes falsos
  por hora, precisão/recall/F1 por evento, matriz de confusão por janelas de 30 min
  e AUC-ROC.

Os parâmetros gerais estão em `config/config.yaml`; os do experimento, no início de
`scripts/experimento_casos.py`.

## Como executar

Requisitos: Python 3.11 ou mais novo (testado com 3.13) e pelo menos 4 GB de RAM livres.

```bash
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 2. Instalar as bibliotecas
pip install -r requirements.txt

# 3. Rodar o experimento, um caso por vez (cada caso leva de 1 a 5 minutos)
python scripts/experimento_casos.py jul_2025
python scripts/experimento_casos.py jan_2026
python scripts/experimento_casos.py nov_2026_b
python scripts/experimento_casos.py nov_2026_a
python scripts/experimento_casos.py jul_2026

# 4. Juntar os resultados e gerar as figuras do artigo
python scripts/resumir_casos.py
python scripts/figuras_artigo.py
```

Correspondência entre nomes: `jul_2025` = caso A, `jan_2026` = B, `nov_2026_b` = C,
`nov_2026_a` = D, `jul_2026` = E.

Saídas:
- `reports/tables/casos_detalhe.csv`: resultado por cenário, caso, sorteio e detector;
- `reports/tables/casos_resumo.csv`: resumo usado nas tabelas do artigo;
- `reports/figures/fig0_sinal_por_regime.png`, `fig1_exemplo_vazamento.png`,
  `fig3_f1_por_caso.png` e `fig4_matrizes_confusao.png`: figuras do artigo.

## Estrutura

```
config/     parâmetros e limites do CLP (anonimizados)
data/raw/   dados de vazão anonimizados
src/        funções (leitura, baseline, detectores, simulação, métricas)
scripts/    experimentos, resumo e figuras
reports/    tabelas e figuras geradas
```

Scripts de versões anteriores do estudo (`executar_pipeline.py`,
`demo_vazamentos_simulados.py`, `experimento_rampas.py`,
`figura_exemplo_vazamento.py`) foram mantidos como histórico; os resultados do artigo
vêm apenas dos passos acima.

## Limitações

Os vazamentos são simulados; não há registro de manutenção que confirme vazamentos
reais nos períodos analisados.
