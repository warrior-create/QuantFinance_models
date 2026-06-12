import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def kalman_filter(prices):
    A = np.array([[1]])
    H = np.array([[1]])
    Q = np.array([[0.0001]])
    R = np.array([[0.1]])

    x_hat = np.array([[prices.iloc[0]]])
    P = np.array([[1]])
    filtered = []

    for z in prices:
        x_hat_minus = A @ x_hat
        P_minus = A @ P @ A.T + Q
        K = P_minus @ H.T @ np.linalg.inv(H @ P_minus @ H.T + R)
        x_hat = x_hat_minus + K @ (z - H @ x_hat_minus)
        P = (np.eye(K.shape[0]) - K @ H) @ P_minus
        filtered.append(x_hat[0, 0])

    return np.array(filtered)


def run_backtest(df, fee=0.001):
    print(f"\nRunning backtest with {fee*100:.2f}% transaction fee...")

    df['Signal'] = np.where(df['Predicted'].shift(-1) > df['Predicted'], 1, -1)
    df['Signal'] = df['Signal'].shift(1).fillna(0)
    df['Market_Returns'] = df['Close'].pct_change()

    trades = df['Signal'].diff().abs() > 0
    df['Strategy_Returns'] = (df['Market_Returns'] * df['Signal']) - (trades * fee)

    df['Cumulative_Market_Returns'] = (1 + df['Market_Returns']).cumprod()
    df['Cumulative_Strategy_Returns'] = (1 + df['Strategy_Returns']).cumprod()

    return df


def calculate_metrics(returns, risk_free_rate=0.0):
    periods = 1440
    mean_r = returns.mean()
    std_r = returns.std()
    neg = returns[returns < 0]
    down_std = neg.std()

    sharpe = (mean_r / std_r) * np.sqrt(periods) if std_r != 0 else 0
    sortino = (mean_r / down_std) * np.sqrt(periods) if down_std != 0 else 0

    cumulative = (1 + returns).cumprod()
    peak = cumulative.expanding(min_periods=1).max()
    drawdown = (cumulative / peak) - 1
    max_dd = drawdown.min()

    return {"Sharpe Ratio": sharpe, "Sortino Ratio": sortino, "Max Drawdown": max_dd}


def plot_results(df):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    fig.suptitle('Kalman Filter Backtest Results', fontsize=16)

    ax1.plot(df['Close'], label='Close', color='blue', alpha=0.7)
    ax1.plot(df['Predicted'], label='Filtered', color='red', linestyle='--')
    ax1.set_title('Price vs. Kalman Estimate')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(df['Cumulative_Strategy_Returns'], label='Strategy', color='green')
    ax2.plot(df['Cumulative_Market_Returns'], label='Market', color='gray', linestyle='--')
    ax2.set_title('Equity Curve')
    ax2.legend()
    ax2.grid(True)

    drawdown = (df['Cumulative_Strategy_Returns'] / df['Cumulative_Strategy_Returns'].cummax()) - 1
    ax3.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
    ax3.set_title('Drawdown')
    ax3.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


def save_trade_log(df):
    trades = []
    active = {}

    for i in range(len(df)):
        sig = df['Signal'].iloc[i]
        if active and sig != active.get('signal'):
            active['exit_date'] = df.index[i]
            active['exit_price'] = df['Close'].iloc[i]
            if active['direction'] == 'Long':
                ret = (active['exit_price'] / active['entry_price']) - 1
            else:
                ret = (active['entry_price'] / active['exit_price']) - 1
            active['return_pct'] = ret * 100
            active['duration'] = active['exit_date'] - active['entry_date']
            trades.append(active)
            active = {}

        if not active and sig != 0:
            active = {
                'entry_date': df.index[i],
                'entry_price': df['Close'].iloc[i],
                'direction': 'Long' if sig == 1 else 'Short',
                'signal': sig
            }

    if active:
        active['exit_date'] = df.index[-1]
        active['exit_price'] = df['Close'].iloc[-1]
        if active['direction'] == 'Long':
            ret = (active['exit_price'] / active['entry_price']) - 1
        else:
            ret = (active['entry_price'] / active['exit_price']) - 1
        active['return_pct'] = ret * 100
        active['duration'] = active['exit_date'] - active['entry_date']
        trades.append(active)

    if trades:
        trades_df = pd.DataFrame(trades)
        trades_df = trades_df.drop(columns=['signal'])
        trades_df = trades_df[['entry_date', 'entry_price', 'exit_date', 'exit_price', 'direction', 'return_pct', 'duration']]
        trades_df.to_csv('trades_log.csv', index=False)
        print("Saved trade log to trades_log.csv")
    else:
        print("No trades executed.")


if __name__ == "__main__":
    try:
        df = pd.read_csv('btcusd_1-min_data.csv')
    except FileNotFoundError:
        print("Missing btcusd_1-min_data.csv in current directory.")
        exit()

    df['Date'] = pd.to_datetime(df['Timestamp'], unit='s')
    df.set_index('Date', inplace=True)

    if df.empty or len(df) < 2:
        print("Not enough data.")
    else:
        print("Applying Kalman filter...")
        df['Predicted'] = kalman_filter(df['Close'])

        FEE = 0.001
        result = run_backtest(df.copy(), fee=FEE)
        metrics = calculate_metrics(result['Strategy_Returns'].dropna())
        metrics['Transaction Fee (%)'] = FEE * 100

        print("\n--- Kalman Filter Backtesting Report ---")
        print(f"Sharpe Ratio:  {metrics['Sharpe Ratio']:.4f}")
        print(f"Sortino Ratio: {metrics['Sortino Ratio']:.4f}")
        print(f"Max Drawdown:  {metrics['Max Drawdown']:.2%}")
        print(f"(Fee per trade: {metrics['Transaction Fee (%)']:.2f}%)")

        pd.DataFrame([metrics]).to_csv('performance_metrics.csv', index=False)
        print("Saved metrics to performance_metrics.csv")

        save_trade_log(result)
        print("-" * 40)
        plot_results(result)
