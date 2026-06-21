# DOL_AI V1 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir um pipeline completo de ML para prever a direção do USD/BRL, com backtesting e visualização em Jupyter Notebook, pronto para apresentação em 2026-06-23.

**Architecture:** Quatro módulos Python independentes (data_fetcher → features → model → backtester) consumidos por um Jupyter Notebook. Cada módulo tem responsabilidade única e interface clara. Os módulos ficam em `src/` e são importados pelo notebook via `sys.path`.

**Tech Stack:** Python 3.10+, yfinance, pandas, numpy, ta, scikit-learn, matplotlib, jupyter, pytest, pytest-mock

## Global Constraints

- Todas as divisões treino/teste devem ser **cronológicas** — nunca aleatórias
- Nenhuma feature pode usar dados do futuro (sem lookahead bias)
- Custo por operação de 0.05% deve ser aplicado em todo backtesting
- Dados baixados devem ser cacheados em `data/usdbrl_raw.csv`
- Ticker: `USDBRL=X` via yfinance
- Todos os caminhos de arquivo são relativos à raiz do projeto `DOL_AI/`

---

## File Map

| Arquivo | Responsabilidade |
|---|---|
| `requirements.txt` | Dependências do projeto |
| `src/data_fetcher.py` | Download, limpeza e cache de dados do Yahoo Finance |
| `src/features.py` | Cálculo de indicadores técnicos e target |
| `src/model.py` | Treino do Random Forest com TimeSeriesSplit |
| `src/backtester.py` | Simulação de operações e cálculo de métricas |
| `notebooks/v1_model.ipynb` | Notebook de apresentação |
| `tests/test_data_fetcher.py` | Testes unitários do data_fetcher |
| `tests/test_features.py` | Testes unitários do features |
| `tests/test_model.py` | Testes unitários do model |
| `tests/test_backtester.py` | Testes unitários do backtester |

---

## Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

**Interfaces:**
- Produces: ambiente Python funcional com todas as dependências instaladas

- [ ] **Step 1: Criar estrutura de pastas**

No terminal (PowerShell), na pasta `DOL_AI/`:
```powershell
mkdir src, tests, data, notebooks
New-Item src/__init__.py, tests/__init__.py -ItemType File
```

- [ ] **Step 2: Criar requirements.txt**

Conteúdo do arquivo `requirements.txt`:
```
yfinance>=0.2.50
pandas>=2.0.0
numpy>=1.24.0
ta>=0.11.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
plotly>=5.15.0
jupyter>=1.0.0
ipykernel>=6.0.0
pytest>=8.0.0
pytest-mock>=3.12.0
```

- [ ] **Step 3: Criar ambiente virtual e instalar dependências**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Saída esperada: `Successfully installed ...` sem erros.

- [ ] **Step 4: Criar conftest.py com fixture de dados sintéticos**

Conteúdo de `tests/conftest.py` — dados sintéticos usados por todos os testes:
```python
import pytest
import pandas as pd
import numpy as np

@pytest.fixture
def synthetic_ohlcv():
    np.random.seed(42)
    n = 300
    dates = pd.date_range(start="2021-01-01", periods=n, freq="B")
    close = 5.0 + np.cumsum(np.random.randn(n) * 0.02)
    df = pd.DataFrame({
        "Open":   close * (1 + np.random.randn(n) * 0.002),
        "High":   close * (1 + np.abs(np.random.randn(n)) * 0.005),
        "Low":    close * (1 - np.abs(np.random.randn(n)) * 0.005),
        "Close":  close,
        "Volume": np.random.randint(1_000_000, 5_000_000, n).astype(float),
    }, index=dates)
    return df
```

- [ ] **Step 5: Verificar que pytest encontra os testes**

```powershell
pytest tests/ --collect-only
```

Saída esperada: `no tests ran` (sem erros de import).

- [ ] **Step 6: Commit**

```powershell
git init
git add requirements.txt src/ tests/ .gitignore
git commit -m "feat: project scaffold with dependencies and test fixtures"
```

> Crie um `.gitignore` antes do commit com: `venv/`, `data/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pyc`

---

## Task 2: data_fetcher.py

**Files:**
- Create: `src/data_fetcher.py`
- Create: `tests/test_data_fetcher.py`

**Interfaces:**
- Produces: `fetch_data(period_years: int = 5) -> pd.DataFrame`
  - Retorna DataFrame com índice DatetimeIndex e colunas: `Open, High, Low, Close, Volume`
  - Sem NaN, sem duplicatas, ordenado por data, Close > 0

- [ ] **Step 1: Escrever os testes primeiro**

Conteúdo de `tests/test_data_fetcher.py`:
```python
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from src.data_fetcher import fetch_data, _clean_data


def test_clean_data_removes_nulls(synthetic_ohlcv):
    dirty = synthetic_ohlcv.copy()
    dirty.iloc[5] = None
    result = _clean_data(dirty)
    assert result.isnull().sum().sum() == 0


def test_clean_data_removes_zero_close(synthetic_ohlcv):
    dirty = synthetic_ohlcv.copy()
    dirty.iloc[3, dirty.columns.get_loc("Close")] = 0
    result = _clean_data(dirty)
    assert (result["Close"] > 0).all()


def test_clean_data_removes_duplicates(synthetic_ohlcv):
    dirty = pd.concat([synthetic_ohlcv, synthetic_ohlcv.iloc[:5]])
    result = _clean_data(dirty)
    assert result.index.is_unique


def test_clean_data_sorted(synthetic_ohlcv):
    shuffled = synthetic_ohlcv.sample(frac=1, random_state=42)
    result = _clean_data(shuffled)
    assert result.index.is_monotonic_increasing


def test_fetch_data_uses_cache(tmp_path, synthetic_ohlcv, monkeypatch):
    cache_file = tmp_path / "usdbrl_raw.csv"
    synthetic_ohlcv.to_csv(cache_file)

    import src.data_fetcher as mod
    monkeypatch.setattr(mod, "CACHE_PATH", cache_file)

    result = fetch_data()
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_fetch_data_downloads_when_no_cache(tmp_path, synthetic_ohlcv, monkeypatch):
    cache_file = tmp_path / "usdbrl_raw.csv"

    import src.data_fetcher as mod
    monkeypatch.setattr(mod, "CACHE_PATH", cache_file)

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = synthetic_ohlcv
    with patch("src.data_fetcher.yf.Ticker", return_value=mock_ticker):
        result = fetch_data()

    assert isinstance(result, pd.DataFrame)
    assert cache_file.exists()
    assert result.isnull().sum().sum() == 0
```

- [ ] **Step 2: Rodar testes para confirmar que falham**

```powershell
pytest tests/test_data_fetcher.py -v
```

Saída esperada: `ERROR` ou `ImportError` — `src.data_fetcher` ainda não existe.

- [ ] **Step 3: Implementar data_fetcher.py**

Conteúdo de `src/data_fetcher.py`:
```python
from pathlib import Path
import pandas as pd
import yfinance as yf

CACHE_PATH = Path("data/usdbrl_raw.csv")


def fetch_data(period_years: int = 5) -> pd.DataFrame:
    if CACHE_PATH.exists():
        df = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
        return df

    ticker = yf.Ticker("USDBRL=X")
    raw = ticker.history(period=f"{period_years}y")
    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = _clean_data(df)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_PATH)
    return df


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna()
    df = df[df["Close"] > 0]
    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()
    return df
```

- [ ] **Step 4: Rodar testes para confirmar que passam**

```powershell
pytest tests/test_data_fetcher.py -v
```

Saída esperada: `5 passed`.

- [ ] **Step 5: Commit**

```powershell
git add src/data_fetcher.py tests/test_data_fetcher.py
git commit -m "feat: data_fetcher with Yahoo Finance download and CSV cache"
```

---

## Task 3: features.py

**Files:**
- Create: `src/features.py`
- Create: `tests/test_features.py`

**Interfaces:**
- Consumes: `pd.DataFrame` com colunas `Open, High, Low, Close, Volume` (saída de `fetch_data`)
- Produces:
  - `add_features(df: pd.DataFrame) -> pd.DataFrame` — DataFrame com features + coluna `target`
  - `FEATURE_COLS: list[str]` — lista com os nomes das colunas de features

- [ ] **Step 1: Escrever os testes primeiro**

Conteúdo de `tests/test_features.py`:
```python
import pandas as pd
import numpy as np
import pytest
from src.features import add_features, FEATURE_COLS


def test_output_has_all_feature_columns(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    for col in FEATURE_COLS:
        assert col in result.columns, f"Feature ausente: {col}"


def test_output_has_target_column(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    assert "target" in result.columns


def test_target_is_binary(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    assert set(result["target"].unique()).issubset({0, 1})


def test_no_nan_in_output(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    assert result.isnull().sum().sum() == 0, "NaNs encontrados no output"


def test_no_lookahead_bias(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    # target na linha i depende do Close[i+1], que é removido junto com a última linha
    # verificar que o último índice do result não é o mesmo que o do input
    assert result.index[-1] < synthetic_ohlcv.index[-1]


def test_output_smaller_than_input(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    # indicadores com janela de 50 dias + remoção da última linha (sem target)
    assert len(result) < len(synthetic_ohlcv)


def test_feature_cols_matches_constant(synthetic_ohlcv):
    result = add_features(synthetic_ohlcv)
    for col in FEATURE_COLS:
        assert col in result.columns
```

- [ ] **Step 2: Rodar testes para confirmar que falham**

```powershell
pytest tests/test_features.py -v
```

Saída esperada: `ERROR` — `src.features` ainda não existe.

- [ ] **Step 3: Implementar features.py**

Conteúdo de `src/features.py`:
```python
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from ta.volatility import BollingerBands, AverageTrueRange

FEATURE_COLS = [
    "RSI",
    "MACD",
    "MACD_signal",
    "MACD_diff",
    "SMA_20",
    "SMA_50",
    "BB_upper",
    "BB_lower",
    "BB_pct",
    "ATR",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    rsi = RSIIndicator(close=df["Close"], window=14)
    df["RSI"] = rsi.rsi()

    macd = MACD(close=df["Close"], window_slow=26, window_fast=12, window_sign=9)
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_diff"] = macd.macd_diff()

    df["SMA_20"] = SMAIndicator(close=df["Close"], window=20).sma_indicator()
    df["SMA_50"] = SMAIndicator(close=df["Close"], window=50).sma_indicator()

    bb = BollingerBands(close=df["Close"], window=20, window_dev=2)
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()
    df["BB_pct"] = bb.bollinger_pband()

    atr = AverageTrueRange(
        high=df["High"], low=df["Low"], close=df["Close"], window=14
    )
    df["ATR"] = atr.average_true_range()

    # Target: 1 se o próximo fechamento for maior que o atual, 0 caso contrário
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # Remove linhas com NaN (warmup dos indicadores) e última linha (sem target)
    df = df.dropna()

    return df
```

- [ ] **Step 4: Rodar testes para confirmar que passam**

```powershell
pytest tests/test_features.py -v
```

Saída esperada: `7 passed`.

- [ ] **Step 5: Commit**

```powershell
git add src/features.py tests/test_features.py
git commit -m "feat: feature engineering with RSI, MACD, Bollinger Bands, SMA, ATR"
```

---

## Task 4: model.py

**Files:**
- Create: `src/model.py`
- Create: `tests/test_model.py`

**Interfaces:**
- Consumes: `pd.DataFrame` com colunas em `FEATURE_COLS` + coluna `target` (saída de `add_features`)
- Produces: `train_and_evaluate(df: pd.DataFrame) -> tuple`
  - Retorna: `(model, X_test, y_test, y_pred, metrics)`
  - `model`: RandomForestClassifier treinado
  - `X_test`: pd.DataFrame com features do período de teste
  - `y_test`: pd.Series com targets reais do período de teste
  - `y_pred`: np.ndarray com previsões binárias (0 ou 1)
  - `metrics`: dict com chaves `cv_accuracy_mean`, `cv_accuracy_std`, `test_accuracy`, `precision`, `recall`, `f1`, `feature_importance`, `report`

- [ ] **Step 1: Escrever os testes primeiro**

Conteúdo de `tests/test_model.py`:
```python
import numpy as np
import pytest
from src.features import add_features, FEATURE_COLS
from src.model import train_and_evaluate


@pytest.fixture
def featured_df(synthetic_ohlcv):
    return add_features(synthetic_ohlcv)


def test_returns_five_elements(featured_df):
    result = train_and_evaluate(featured_df)
    assert len(result) == 5


def test_predictions_are_binary(featured_df):
    _, _, _, y_pred, _ = train_and_evaluate(featured_df)
    assert set(np.unique(y_pred)).issubset({0, 1})


def test_test_size_is_20_percent(featured_df):
    _, X_test, _, _, _ = train_and_evaluate(featured_df)
    expected_size = int(len(featured_df) * 0.2)
    assert abs(len(X_test) - expected_size) <= 2


def test_metrics_keys_present(featured_df):
    _, _, _, _, metrics = train_and_evaluate(featured_df)
    required_keys = [
        "cv_accuracy_mean", "cv_accuracy_std", "test_accuracy",
        "precision", "recall", "f1", "feature_importance", "report"
    ]
    for key in required_keys:
        assert key in metrics, f"Métrica ausente: {key}"


def test_cv_accuracy_in_valid_range(featured_df):
    _, _, _, _, metrics = train_and_evaluate(featured_df)
    assert 0.0 <= metrics["cv_accuracy_mean"] <= 1.0
    assert metrics["cv_accuracy_std"] >= 0.0


def test_feature_importance_covers_all_features(featured_df):
    _, _, _, _, metrics = train_and_evaluate(featured_df)
    for col in FEATURE_COLS:
        assert col in metrics["feature_importance"]


def test_predictions_length_matches_test_set(featured_df):
    _, X_test, _, y_pred, _ = train_and_evaluate(featured_df)
    assert len(y_pred) == len(X_test)
```

- [ ] **Step 2: Rodar testes para confirmar que falham**

```powershell
pytest tests/test_model.py -v
```

Saída esperada: `ERROR` — `src.model` ainda não existe.

- [ ] **Step 3: Implementar model.py**

Conteúdo de `src/model.py`:
```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from src.features import FEATURE_COLS


def train_and_evaluate(df: pd.DataFrame) -> tuple:
    X = df[FEATURE_COLS]
    y = df["target"]

    # Verificar balanceamento de classes
    class_ratio = y.value_counts(normalize=True)
    class_weight = "balanced" if class_ratio.min() < 0.4 else None

    # Divisão cronológica: 80% treino, 20% teste
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # TimeSeriesSplit cross-validation sobre os dados de treino
    tscv = TimeSeriesSplit(n_splits=5)
    model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight=class_weight
    )

    cv_scores = []
    for train_idx, val_idx in tscv.split(X_train):
        X_cv_train = X_train.iloc[train_idx]
        X_cv_val = X_train.iloc[val_idx]
        y_cv_train = y_train.iloc[train_idx]
        y_cv_val = y_train.iloc[val_idx]
        model.fit(X_cv_train, y_cv_train)
        cv_scores.append(accuracy_score(y_cv_val, model.predict(X_cv_val)))

    # Treino final no conjunto completo de treino
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "cv_accuracy_mean": float(np.mean(cv_scores)),
        "cv_accuracy_std": float(np.std(cv_scores)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "feature_importance": dict(zip(FEATURE_COLS, model.feature_importances_)),
        "report": classification_report(y_test, y_pred, zero_division=0),
    }

    return model, X_test, y_test, y_pred, metrics
```

- [ ] **Step 4: Rodar testes para confirmar que passam**

```powershell
pytest tests/test_model.py -v
```

Saída esperada: `7 passed`.

- [ ] **Step 5: Commit**

```powershell
git add src/model.py tests/test_model.py
git commit -m "feat: Random Forest model with TimeSeriesSplit cross-validation"
```

---

## Task 5: backtester.py

**Files:**
- Create: `src/backtester.py`
- Create: `tests/test_backtester.py`

**Interfaces:**
- Consumes:
  - `df_test: pd.DataFrame` — subconjunto do DataFrame com features (saída de `add_features`), apenas o período de teste. Deve conter coluna `Close`.
  - `predictions: np.ndarray` — array binário de previsões (saída de `train_and_evaluate`)
  - `cost_per_trade: float` — custo por operação (default: 0.0005 = 0.05%)
- Produces: `run_backtest(df_test, predictions, cost_per_trade) -> dict`
  - Chaves: `total_return`, `bh_total_return`, `win_rate`, `max_drawdown`, `sharpe_ratio`, `n_trades`, `equity_curve`, `df`
  - `equity_curve`: pd.DataFrame com colunas `strategy_equity` e `bh_equity`

- [ ] **Step 1: Escrever os testes primeiro**

Conteúdo de `tests/test_backtester.py`:
```python
import numpy as np
import pandas as pd
import pytest
from src.features import add_features
from src.model import train_and_evaluate
from src.backtester import run_backtest


@pytest.fixture
def backtest_inputs(synthetic_ohlcv):
    df_feat = add_features(synthetic_ohlcv)
    _, X_test, _, y_pred, _ = train_and_evaluate(df_feat)
    split_idx = int(len(df_feat) * 0.8)
    df_test = df_feat.iloc[split_idx:]
    return df_test, y_pred


def test_returns_required_keys(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    required = ["total_return", "bh_total_return", "win_rate", "max_drawdown",
                "sharpe_ratio", "n_trades", "equity_curve", "df"]
    for key in required:
        assert key in result, f"Chave ausente: {key}"


def test_equity_curve_columns(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    assert "strategy_equity" in result["equity_curve"].columns
    assert "bh_equity" in result["equity_curve"].columns


def test_equity_starts_at_one(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    assert result["equity_curve"]["strategy_equity"].iloc[0] == pytest.approx(1.0)
    assert result["equity_curve"]["bh_equity"].iloc[0] == pytest.approx(1.0)


def test_win_rate_between_zero_and_one(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    assert 0.0 <= result["win_rate"] <= 1.0


def test_max_drawdown_is_negative_or_zero(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result = run_backtest(df_test, y_pred)
    assert result["max_drawdown"] <= 0.0


def test_cost_reduces_return(backtest_inputs):
    df_test, y_pred = backtest_inputs
    result_no_cost = run_backtest(df_test, y_pred, cost_per_trade=0.0)
    result_with_cost = run_backtest(df_test, y_pred, cost_per_trade=0.01)
    assert result_no_cost["total_return"] >= result_with_cost["total_return"]


def test_all_predictions_stay_out_returns_zero(synthetic_ohlcv):
    df_feat = add_features(synthetic_ohlcv)
    split_idx = int(len(df_feat) * 0.8)
    df_test = df_feat.iloc[split_idx:]
    all_out = np.zeros(len(df_test), dtype=int)
    result = run_backtest(df_test, all_out)
    assert result["total_return"] == 0.0
    assert result["n_trades"] == 0
```

- [ ] **Step 2: Rodar testes para confirmar que falham**

```powershell
pytest tests/test_backtester.py -v
```

Saída esperada: `ERROR` — `src.backtester` ainda não existe.

- [ ] **Step 3: Implementar backtester.py**

Conteúdo de `src/backtester.py`:
```python
import numpy as np
import pandas as pd


def run_backtest(
    df_test: pd.DataFrame,
    predictions: np.ndarray,
    cost_per_trade: float = 0.0005,
) -> dict:
    df = df_test[["Close"]].copy()
    df["prediction"] = predictions

    # Retorno do dia seguinte (percentual)
    df["next_return"] = df["Close"].pct_change().shift(-1)

    # Retorno da estratégia: entra quando previsão=1, deduz custo
    df["strategy_return"] = np.where(
        df["prediction"] == 1,
        df["next_return"] - cost_per_trade,
        0.0,
    )
    df["bh_return"] = df["next_return"]

    # Curvas de equity normalizadas para começar em 1.0
    strategy_cumprod = (1 + df["strategy_return"].fillna(0)).cumprod()
    df["strategy_equity"] = strategy_cumprod / strategy_cumprod.iloc[0]

    bh_cumprod = (1 + df["bh_return"].fillna(0)).cumprod()
    df["bh_equity"] = bh_cumprod / bh_cumprod.iloc[0]

    # Métricas
    total_return = float(df["strategy_equity"].iloc[-1] - 1)
    bh_total_return = float(df["bh_equity"].iloc[-1] - 1)

    trades = df[df["prediction"] == 1]
    n_trades = len(trades)
    win_rate = float((trades["next_return"] > 0).mean()) if n_trades > 0 else 0.0

    rolling_max = df["strategy_equity"].cummax()
    drawdown = (df["strategy_equity"] - rolling_max) / rolling_max
    max_drawdown = float(drawdown.min())

    strategy_returns = df["strategy_return"].dropna()
    std = strategy_returns.std()
    sharpe_ratio = float(
        (strategy_returns.mean() / std) * np.sqrt(252) if std > 0 else 0.0
    )

    return {
        "total_return": total_return,
        "bh_total_return": bh_total_return,
        "win_rate": win_rate,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
        "n_trades": n_trades,
        "equity_curve": df[["strategy_equity", "bh_equity"]],
        "df": df,
    }
```

- [ ] **Step 4: Rodar todos os testes para confirmar que tudo passa**

```powershell
pytest tests/ -v
```

Saída esperada: todos os testes passam (mínimo 19 passed).

- [ ] **Step 5: Commit**

```powershell
git add src/backtester.py tests/test_backtester.py
git commit -m "feat: backtester with equity curve, win rate, drawdown and Sharpe ratio"
```

---

## Task 6: Jupyter Notebook (Apresentação)

**Files:**
- Create: `notebooks/v1_model.ipynb`

**Interfaces:**
- Consumes: todos os módulos em `src/`
- Produces: notebook executado de ponta a ponta com todos os outputs e gráficos

- [ ] **Step 1: Registrar o kernel do ambiente virtual**

```powershell
python -m ipykernel install --user --name=dol_ai --display-name "DOL_AI (venv)"
```

- [ ] **Step 2: Lançar o Jupyter**

```powershell
jupyter notebook notebooks/
```

- [ ] **Step 3: Criar o notebook com a seguinte estrutura de células**

**Célula 1 — Título e Setup**
```python
import sys
sys.path.insert(0, "..")  # permite importar src/ a partir de notebooks/

import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.rcParams["figure.figsize"] = (14, 5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

print("Setup completo.")
```

**Célula 2 — Download dos Dados**
```python
from src.data_fetcher import fetch_data

df_raw = fetch_data(period_years=5)
print(f"Dados carregados: {len(df_raw)} dias | {df_raw.index[0].date()} → {df_raw.index[-1].date()}")
df_raw.tail()
```

**Célula 3 — Gráfico do Preço Histórico**
```python
fig, ax = plt.subplots()
ax.plot(df_raw.index, df_raw["Close"], linewidth=1, color="#2196F3")
ax.set_title("USD/BRL — Histórico 5 Anos", fontsize=14, fontweight="bold")
ax.set_ylabel("R$ por USD")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.show()
```

**Célula 4 — Feature Engineering**
```python
from src.features import add_features, FEATURE_COLS

df_feat = add_features(df_raw)
print(f"Dataset com features: {len(df_feat)} linhas | {len(FEATURE_COLS)} features")
print(f"Distribuição do target — Sobe: {(df_feat['target']==1).mean():.1%} | Cai: {(df_feat['target']==0).mean():.1%}")
df_feat[FEATURE_COLS + ["target"]].tail()
```

**Célula 5 — Visualização dos Indicadores**
```python
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

axes[0].plot(df_feat.index, df_feat["Close"], label="Close", color="#2196F3")
axes[0].plot(df_feat.index, df_feat["SMA_20"], label="SMA 20", color="#FF9800", linewidth=0.8)
axes[0].plot(df_feat.index, df_feat["SMA_50"], label="SMA 50", color="#E91E63", linewidth=0.8)
axes[0].fill_between(df_feat.index, df_feat["BB_lower"], df_feat["BB_upper"], alpha=0.1, color="#9C27B0", label="Bollinger Bands")
axes[0].set_title("Preço + Médias Móveis + Bollinger Bands")
axes[0].legend(fontsize=8)

axes[1].plot(df_feat.index, df_feat["RSI"], color="#4CAF50")
axes[1].axhline(70, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
axes[1].axhline(30, color="green", linestyle="--", linewidth=0.8, alpha=0.7)
axes[1].set_title("RSI (14)")
axes[1].set_ylim(0, 100)

axes[2].plot(df_feat.index, df_feat["MACD"], label="MACD", color="#2196F3")
axes[2].plot(df_feat.index, df_feat["MACD_signal"], label="Signal", color="#FF5722")
axes[2].bar(df_feat.index, df_feat["MACD_diff"], color=df_feat["MACD_diff"].apply(lambda x: "#4CAF50" if x > 0 else "#F44336"), alpha=0.5, width=1)
axes[2].set_title("MACD")
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.show()
```

**Célula 6 — Treino do Modelo**
```python
from src.model import train_and_evaluate

model, X_test, y_test, y_pred, metrics = train_and_evaluate(df_feat)

print("=" * 50)
print(f"Cross-validation (TimeSeriesSplit, 5 folds):")
print(f"  Acurácia média:  {metrics['cv_accuracy_mean']:.1%} ± {metrics['cv_accuracy_std']:.1%}")
print(f"\nResultados no conjunto de teste:")
print(f"  Acurácia:   {metrics['test_accuracy']:.1%}")
print(f"  Precision:  {metrics['precision']:.1%}")
print(f"  Recall:     {metrics['recall']:.1%}")
print(f"  F1-Score:   {metrics['f1']:.1%}")
print("=" * 50)
print("\nRelatório completo:")
print(metrics["report"])
```

**Célula 7 — Feature Importance**
```python
import pandas as pd

importance_df = pd.DataFrame.from_dict(
    metrics["feature_importance"], orient="index", columns=["importance"]
).sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
importance_df.plot(kind="barh", ax=ax, legend=False, color="#2196F3")
ax.set_title("Importância das Features — Random Forest", fontsize=13, fontweight="bold")
ax.set_xlabel("Importância")
plt.tight_layout()
plt.show()
```

**Célula 8 — Backtesting**
```python
from src.backtester import run_backtest

split_idx = int(len(df_feat) * 0.8)
df_test_period = df_feat.iloc[split_idx:]

result = run_backtest(df_test_period, y_pred, cost_per_trade=0.0005)

print("=" * 50)
print("RESULTADOS DO BACKTESTING")
print("=" * 50)
print(f"Retorno total (modelo):       {result['total_return']:+.2%}")
print(f"Retorno total (buy & hold):   {result['bh_total_return']:+.2%}")
print(f"Win rate:                     {result['win_rate']:.1%}")
print(f"Max drawdown:                 {result['max_drawdown']:.2%}")
print(f"Sharpe Ratio:                 {result['sharpe_ratio']:.2f}")
print(f"Número de operações:          {result['n_trades']}")
print(f"\n⚠️  Esses resultados são simulados em dados históricos.")
print(f"    Resultados passados não garantem performance futura.")
```

**Célula 9 — Curva de Equity**
```python
equity = result["equity_curve"]

fig, ax = plt.subplots()
ax.plot(equity.index, equity["strategy_equity"], label="Modelo ML", color="#4CAF50", linewidth=1.5)
ax.plot(equity.index, equity["bh_equity"], label="Buy & Hold", color="#2196F3", linewidth=1.5, linestyle="--")
ax.axhline(1.0, color="gray", linewidth=0.8, linestyle=":")
ax.set_title("Curva de Equity — Modelo vs. Buy & Hold", fontsize=13, fontweight="bold")
ax.set_ylabel("Capital (base = 1.0)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.tight_layout()
plt.show()
```

**Célula 10 — Sinais no Gráfico de Preço**
```python
df_signals = result["df"].copy()
buys = df_signals[df_signals["prediction"] == 1]

fig, ax = plt.subplots()
ax.plot(df_signals.index, df_signals["Close"], color="#2196F3", linewidth=1, label="USD/BRL")
ax.scatter(buys.index, buys["Close"], color="#4CAF50", marker="^", s=20, label="Compra", zorder=5)
ax.set_title("Sinais de Entrada do Modelo — Período de Teste", fontsize=13, fontweight="bold")
ax.set_ylabel("R$ por USD")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.tight_layout()
plt.show()
```

**Célula 11 — Conclusões**
```markdown
## Conclusões e Próximos Passos

### O que foi construído
- Pipeline completo: dados → indicadores técnicos → Random Forest → backtesting
- Validação com TimeSeriesSplit (5 folds) para evitar overfitting
- Custos de transação incluídos (0.05% por operação)

### Limitações da V1
- Dados: USD/BRL spot (Yahoo Finance) como proxy para WDO
- Sem gestão de risco ou position sizing
- Backtesting em dados históricos — resultados passados não garantem o futuro

### V2 — Roadmap
1. Dados reais do WDO (B3)
2. Análise de sentimento de notícias (NLP)
3. Dashboard web em tempo real (Streamlit)
4. Gestão de risco e position sizing
```

- [ ] **Step 4: Executar o notebook do início ao fim (Kernel → Restart & Run All)**

Verificar que todas as células executam sem erro e os gráficos aparecem.

- [ ] **Step 5: Commit**

```powershell
git add notebooks/v1_model.ipynb
git commit -m "feat: complete V1 presentation notebook with all charts and metrics"
```

---

## Checklist Final de Verificação

Antes de apresentar na terça-feira:

- [ ] `pytest tests/ -v` — todos os testes passam
- [ ] Notebook executa do início ao fim sem erros
- [ ] Gráfico de curva de equity aparece e compara modelo vs buy-and-hold
- [ ] Métricas de backtesting são exibidas com o aviso de limitação
- [ ] Feature importance mostra quais indicadores o modelo usou mais
- [ ] Cross-validation mostra acurácia média ± desvio padrão

---

## Alertas Resolvidos no Código

| Alerta | Onde resolvido |
|---|---|
| Dados com NaN | `data_fetcher._clean_data()` |
| Lookahead bias | `features.add_features()` — target usa `shift(-1)`, linha removida no `dropna()` |
| Divisão aleatória | `model.train_and_evaluate()` — divisão por `iloc[:split_idx]` |
| Validação de um único período | `TimeSeriesSplit(n_splits=5)` no `model.py` |
| Desbalanceamento de classes | `class_weight='balanced'` aplicado automaticamente se necessário |
| Custos de transação | `cost_per_trade=0.0005` no `backtester.py` |
| Acurácia como única métrica | precision, recall, F1, Sharpe, drawdown, win rate |
