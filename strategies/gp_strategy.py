import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from features.gp_features import prepare_features, scale_features, train_test_split
from models.gp_model import train_gpr, generate_gp_signals
from backtesting.engine import backtest
from visualisation.plots import plot_gp_strategy, plot_strategy_returns


def run_gp_strategy(data):

    data = data.copy()
    X, y, indices = prepare_features(data)
    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)
    print("NaNs in X:", np.isnan(X).sum())
    print("NaNs in y:", np.isnan(y).sum())


    X_train, X_test, y_train, y_test, indices_train, indices_test = train_test_split(X, y, indices)
    print("\nTrain size:", X_train.shape[0])
    print("Test size:", X_test.shape[0])

    
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    X_train_scaled = X_train_scaled[-2000:]
    y_train = y_train[-2000:]

    print("\nFeature scaling complete.")
    print("Train feature mean (should be ~0):", np.mean(X_train_scaled, axis=0))
    print("Train feature std (should be ~1):", np.std(X_train_scaled, axis=0))

    gpr = train_gpr(X_train_scaled, y_train)
    gpr.fit(X_train_scaled, y_train)

    print("\nOptimised Kernel:")
    print(gpr.kernel_)

    print("\nGenerating predictions...")
    y_pred, y_std = gpr.predict(X_test_scaled, return_std=True)

    print("Prediction mean:", np.mean(y_pred))
    print("Prediction std (mean uncertainty):", np.mean(y_std))


    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nTest MSE:", mse)
    print("Test R2:", r2)

    print("\nActual return mean:", np.mean(y_test))
    print("Predicted return mean:", np.mean(y_pred))

    # Correlation sanity check
    correlation = np.corrcoef(y_test, y_pred)[0, 1]
    print("Correlation between actual and predicted:", correlation)

    threshold = np.percentile(y_std, 50)  # median uncertainty

    signals = np.where(y_std < threshold, np.sign(y_pred), 0)

    strategy_returns = signals * y_test
    cumulative_strategy = np.cumsum(strategy_returns)
    cumulative_market = np.cumsum(y_test)

    print("\nAverage strategy return:", np.mean(strategy_returns))
    print("Number of trades:", np.sum(signals != 0))

    plot_gp_strategy(indices_test, y_test, y_pred, y_std, cumulative_market, cumulative_strategy)

    df_test = data.loc[indices_test].copy()
    df_test['signal'] = signals
    portfolio_values = backtest(df_test)

    plot_strategy_returns(portfolio_values, title="GP Strategy Returns")
    return portfolio_values, df_test, gpr