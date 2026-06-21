# DOL_AI V1 — Design Spec
**Data:** 2026-06-21  
**Prazo:** 2026-06-23 (terça-feira)  
**Status:** Aprovado para implementação

---

## Objetivo

Construir uma V1 de um modelo de trading para futuros de dólar (WDO/B3) que:
- Baixa dados históricos de USD/BRL automaticamente
- Calcula indicadores técnicos como features
- Treina um modelo de ML (Random Forest) para prever subida ou queda
- Executa um backtesting simulando operações com custo
- Apresenta os resultados em um Jupyter Notebook

O objetivo da V1 é uma **prova de conceito sólida**, não um sistema de trading em produção.

---

## Arquitetura

```
Yahoo Finance (yfinance)
     ↓
data_fetcher.py  →  limpeza de dados  →  CSV em cache (data/)
     ↓
features.py      →  RSI, MACD, Bollinger Bands, MA 20/50, ATR  →  target (1=sobe, 0=cai)
     ↓
model.py         →  Random Forest classifier  →  previsões por dia
     ↓
backtester.py    →  simula operações com custo  →  métricas + gráficos
     ↓
notebooks/v1_model.ipynb  →  narrativa completa para apresentação
```

### Estrutura de arquivos

```
DOL_AI/
├── src/
│   ├── data_fetcher.py
│   ├── features.py
│   ├── model.py
│   └── backtester.py
├── data/                  # CSVs em cache (não versionar dados sensíveis)
├── notebooks/
│   └── v1_model.ipynb
├── 2026-06-21-dol-ai-v1-design.md
└── requirements.txt
```

---

## Módulos

### 1. `data_fetcher.py`
- Ticker: `USDBRL=X` via `yfinance`
- Período: últimos 5 anos, dados diários
- Limpeza obrigatória: remoção de NaNs, verificação de gaps e valores inconsistentes
- Cache: salva em `data/usdbrl_raw.csv` para evitar downloads repetidos
- Retorna: `pd.DataFrame` com colunas Open, High, Low, Close, Volume

### 2. `features.py`
- Input: DataFrame limpo do data_fetcher
- Indicadores calculados:
  - RSI (14 períodos)
  - MACD (12, 26, 9)
  - Médias Móveis Simples: SMA_20, SMA_50
  - Bollinger Bands (20 períodos, 2 desvios)
  - ATR (14 períodos)
- Target: `1` se `Close[t+1] > Close[t]`, senão `0`
- Restrição crítica: todas as features usam apenas dados do passado (sem lookahead)
- Remove linhas com NaN resultantes do cálculo dos indicadores
- Retorna: DataFrame com features + coluna `target`

### 3. `model.py`
- Algoritmo: `RandomForestClassifier` (scikit-learn)
- Divisão treino/teste: **cronológica** — 80% primeiros dados para treino, 20% mais recentes para teste
- Nunca dividir aleatoriamente (violaria a ordem temporal)
- **Validação cruzada temporal:** `TimeSeriesSplit` com 5 folds aplicado sobre os dados de treino
  - Cada fold respeita a ordem cronológica (treino sempre antes do teste)
  - Resultado reportado: média e desvio padrão da acurácia entre os folds
  - Objetivo: garantir que o desempenho não é específico de um único período
- Verificação de balanceamento de classes; aplicar `class_weight='balanced'` se desequilíbrio > 60/40
- Métricas de avaliação: acurácia, precision, recall, F1 (por classe)
- Feature importance: registrar e exibir no notebook
- Retorna: modelo treinado + previsões no conjunto de teste + métricas

### 4. `backtester.py`
- Input: previsões do modelo + preços reais do período de teste
- Lógica:
  - `previsão = 1` → compra no fechamento, vende no fechamento do dia seguinte
  - `previsão = 0` → fica fora (sem posição short na V1)
- Custo por operação: parâmetro configurável (default: 0.05% por trade, estimativa conservadora)
- Métricas calculadas:
  - Retorno total (%)
  - Win rate (% de trades lucrativos)
  - Max drawdown (maior queda consecutiva)
  - Sharpe Ratio (retorno / desvio padrão dos retornos diários × √252)
- Benchmark: retorno de buy-and-hold no mesmo período (para comparação)
- Gráficos:
  - Curva de equity do modelo vs. buy-and-hold
  - Gráfico de preço com pontos de entrada marcados
  - Tabela de métricas

### 5. `notebooks/v1_model.ipynb`
- Narrativa linear: importa os módulos e executa cada etapa
- Estrutura das células:
  1. Setup e imports
  2. Download e limpeza dos dados
  3. Cálculo de features + visualização dos indicadores
  4. Treino do modelo + métricas de classificação
  5. Backtesting + gráficos de resultado
  6. Conclusões e próximos passos (V2)

---

## Stack Tecnológica

| Biblioteca | Uso |
|---|---|
| `yfinance` | Download de dados históricos |
| `pandas` | Manipulação de dados |
| `numpy` | Cálculos numéricos |
| `ta` | Cálculo de indicadores técnicos |
| `scikit-learn` | Random Forest + métricas |
| `matplotlib` / `plotly` | Gráficos |
| `jupyter` | Notebook de apresentação |

---

## Alertas e Mitigações

| # | Alerta | Severidade | Mitigação |
|---|---|---|---|
| 1 | Dados spot (USD/BRL) ≠ futuros WDO exatos | Média | Aceitável para V1; V2 usa dados reais do WDO |
| 2 | Qualidade dos dados do Yahoo Finance (gaps, NaNs) | Alta | Limpeza obrigatória no data_fetcher.py |
| 3 | Lookahead bias (usar dados do futuro no treino) | Crítica | Divisão cronológica + features apenas do passado |
| 4 | Divisão aleatória de dados (erro clássico) | Crítica | Divisão sempre cronológica (80/20 por data) + TimeSeriesSplit com 5 folds |
| 5 | Desbalanceamento de classes | Média | Verificar distribuição; usar class_weight='balanced' |
| 6 | Acurácia como única métrica | Alta | Usar precision, recall, F1 + resultado financeiro |
| 7 | Custos de transação ignorados | Alta | Parâmetro de custo por trade no backtester |
| 8 | Overfitting / resultados inflados no backtest | Alta | Ser transparente na apresentação; validar fora da amostra |
| 9 | Excesso de features (ruído vs. padrão) | Média | Limitar a 5 indicadores na V1 |

---

## O que esta V1 É e NÃO É

**É:**
- Uma prova de conceito funcional e bem estruturada
- Um pipeline completo de ponta a ponta
- Uma base sólida para evoluir para V2

**NÃO é:**
- Um sistema de trading pronto para operar com dinheiro real
- Uma garantia de retorno futuro
- Um modelo validado o suficiente para produção

---

## Roadmap pós-V1

- **V2:** Análise de sentimento de notícias (NLP) como features adicionais
- **V2:** Dados reais do WDO (B3) em substituição ao spot USD/BRL
- **V2:** Dashboard web (Streamlit) para monitoramento em tempo real
- **V3:** Gestão de risco, position sizing, paper trading

---

## Tech Debt Conhecido

- Sem testes automatizados na V1 (aceitável para prova de conceito)
- Sem logging estruturado
- Sem validação de hyperparâmetros do modelo (GridSearch / Optuna)
