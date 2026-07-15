# DOL_AI — Contexto para o Claude

## O que é este projeto

Sistema de trading algorítmico para contratos futuros de dólar (WDO) na B3. Desenvolvido em Python. A V1 é uma prova de conceito com dados USD/BRL spot do Yahoo Finance. A V2 (próxima etapa) será feita no MetaTrader 5 com dados reais do WDO.

## Estado atual

- **V1 completa** — pasta `V1/`
- **28 testes passando** (`pytest V1/tests/ -v`)
- **Resultados analisados e interpretados** (ver seção abaixo)
- **Próximo passo confirmado:** backtesting no MetaTrader 5 (Windows)

## Estrutura do projeto

```
DOL_AI/
├── CLAUDE.md                        ← este arquivo
└── V1/
    ├── src/
    │   ├── data_fetcher.py          ← download USDBRL=X via yfinance + cache CSV
    │   ├── features.py              ← RSI, MACD, BB, SMA_20/50, ATR + target
    │   ├── model.py                 ← RandomForest + TimeSeriesSplit(5)
    │   └── backtester.py            ← equity curve, win rate, drawdown, Sharpe
    ├── notebooks/
    │   └── v1_model.ipynb           ← notebook de apresentação (já executado)
    ├── tests/                       ← 28 testes unitários
    ├── venv/                        ← ambiente virtual Python (Mac)
    ├── requirements.txt
    ├── 2026-06-21-dol-ai-v1-design.md   ← spec completo da V1
    └── 2026-06-21-dol-ai-v1-plan.md     ← plano de implementação da V1
```

## Como o pipeline funciona

```
Yahoo Finance (USDBRL=X)
    ↓
data_fetcher.py  →  1300 dias de OHLCV limpos, cache em data/usdbrl_raw.csv
    ↓
features.py      →  10 indicadores técnicos + target binário (sobe=1 / cai=0)
    ↓
model.py         →  Random Forest, divisão cronológica 80/20, TimeSeriesSplit(5 folds)
    ↓
backtester.py    →  simula trades: entra quando previsão=1, custo=0.05% por trade
    ↓
v1_model.ipynb   →  apresentação completa com gráficos
```

### Features calculadas (FEATURE_COLS)
- RSI (14 períodos)
- MACD, MACD_signal, MACD_diff (12, 26, 9)
- SMA_20, SMA_50
- BB_upper, BB_lower, BB_pct (Bollinger Bands 20 períodos, 2σ)
- ATR (14 períodos)

### Regras críticas de implementação
- Divisão treino/teste SEMPRE cronológica — nunca aleatória
- Nenhuma feature usa dados do futuro (target = Close.shift(-1), última linha removida)
- Custo por trade: 0.0005 (0.05%)
- class_weight='balanced' automático se desbalanceamento > 60/40

## Resultados da V1 (analisados em 2026-07-14)

### Dados
- Período: 2021-07-14 a 2026-07-14 (5 anos)
- 1300 dias brutos → 1250 após cálculo de indicadores
- Distribuição do target: Sobe 48.6% / Cai 51.4% (balanceado)

### Desempenho do modelo
| Métrica | Valor | Interpretação |
|---|---|---|
| CV Acurácia | 49.2% ± 3.1% | Abaixo do acaso (50%), consistente entre períodos |
| Acurácia no teste | 47.6% | Erra mais do que acerta |
| Precision (classe 1) | 46.7% | Quando prevê subida, acerta 46.7% das vezes |
| Recall (classe 1) | 64.2% | Captura 64% das subidas reais — modelo agressivo demais |
| F1-Score (classe 1) | 54.0% | Melhor em prever subida do que queda |
| F1-Score (classe 0) | 39.0% | Ruim em prever queda |

### Resultado financeiro do backtesting
| Métrica | Valor | Interpretação |
|---|---|---|
| Retorno modelo | -11.89% | Perdeu dinheiro |
| Retorno buy & hold | -8.22% | O próprio dólar caiu no período (real valorizou) |
| Win rate | 46.1% | Menos da metade dos trades lucrativos |
| Max drawdown | -12.52% | Maior queda de capital acumulada |
| Sharpe Ratio | -1.38 | Negativo — risco não recompensado, pior que ficar em caixa |
| Nº de operações | 165 trades em ~250 dias úteis |

### Conclusão honesta da V1
O modelo não funciona como estratégia de trading. Indicadores técnicos clássicos + Random Forest não conseguem prever USD/BRL melhor que o acaso. Os custos de transação agravam o resultado. Isso era esperado — a V1 é uma prova de conceito, não um sistema pronto.

O padrão principal identificado: o modelo é generoso demais em prever subida (alto recall, baixa precision), gerando entradas excessivas que acumulam custo e perda.

## Ambiente de desenvolvimento

### Mac (máquina atual)
- Python: Anaconda 3.9.6 em `/Users/thiagogouveia/opt/anaconda3`
- Venv: `V1/venv/` (criada com Python 3.9.6)
- Jupyter: `V1/venv/bin/jupyter notebook V1/notebooks/`
- Kernel registrado: `dol_ai` → aponta para `V1/venv/bin/python`
- Rodar testes: `cd V1 && pytest tests/ -v`

### Windows (próxima máquina)
- MetaTrader 5 instalado
- Objetivo: backtesting com dados reais do WDO usando o MT5
- Python para MT5: usar `MetaTrader5` package (`pip install MetaTrader5`)

## Próxima etapa — V2 com MetaTrader 5

O usuário quer migrar o backtesting para o MetaTrader 5 no Windows. O MT5 tem:
- Dados reais do contrato WDO (futuro de dólar da B3) — resolve a principal limitação da V1
- Engine de backtesting nativa com simulação de ordem, spread e slippage reais
- Python API (`import MetaTrader5 as mt5`) para acessar dados históricos via código

### O que muda da V1 para a V2
| Aspecto | V1 | V2 |
|---|---|---|
| Dados | USD/BRL spot (Yahoo Finance) | WDO futuro real (MT5/B3) |
| Backtesting | Simulado em Python | MT5 Strategy Tester ou Python + dados MT5 |
| Custo | Estimativa 0.05% | Custo real do WDO (spread + corretagem) |
| Timeframe | Diário | A definir (pode ser intraday) |

## Roadmap completo

- **V1** ✅ Prova de conceito: USD/BRL spot, Random Forest, backtesting Python
- **V2** 🔜 Dados reais WDO via MT5, backtesting mais fiel, análise de sentimento (NLP)
- **V3** Gestão de risco, position sizing, paper trading, dashboard Streamlit
