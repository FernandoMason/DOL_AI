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
