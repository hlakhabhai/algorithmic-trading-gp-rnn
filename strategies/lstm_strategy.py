import numpy as np
import torch
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score

from features.lstm_features import prepare_lstm_sequences, split_and_scale_lstm
from models.lstm_model import LSTMRegressor, LSTMClassifier, train_lstm, predict_lstm
from backtesting.engine import backtest
from evaluation.analysis import compare_to_benchmark
from visualisation.plots import plot_strategy_returns


def run_lstm_strategy(data, sequence_length=20, hidden_size=64, num_layers=2, dropout=0.2, epochs=200,
                      batch_size=64, learning_rate=1e-3):
    """
    End to end LSTM strat pipeline:
    -feature preparation
    -model training (regression & classification)
    -evaluation and backtesting.
    """
    data = data.copy()

    print("Preparing LSTM sequences...")
    X, y, y_class, indices = prepare_lstm_sequences(data, sequence_length)
    print(f"Sequence shape: {X.shape}") #(samples, sequence_length, features)

    (X_train, X_test,
     y_train, y_test,
     y_class_train, 
     y_class_test,
     idx_train, idx_test,
     scaler) = split_and_scale_lstm(X, y, y_class, indices)

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    n_features = X_train.shape[2] #15

    results = {}

    #Regression
    print(f"\n{'='*40}")
    print("LSTM Regression")
    print(f"{'='*40}")

    lstm_reg = LSTMRegressor(input_size=n_features, hidden_size=hidden_size,num_layers=num_layers, dropout=dropout)
    lstm_reg = train_lstm(lstm_reg, X_train, y_train, task='regression',epochs=epochs, batch_size=batch_size,
                           learning_rate=learning_rate)

    y_pred_reg = predict_lstm(lstm_reg, X_test, task='regression')

    mse  = mean_squared_error(y_test, y_pred_reg)
    r2   = r2_score(y_test, y_pred_reg)
    corr = np.corrcoef(y_test, y_pred_reg)[0, 1]
    print(f"MSE:         {mse:.6f}")
    print(f"R2:          {r2:.6f}")
    print(f"Correlation: {corr:.6f}")

    signals_reg = np.sign(y_pred_reg)
    df_test = data.loc[idx_test].copy()
    df_test['signal'] = signals_reg
    pv_reg =backtest(df_test)
    print("\n--- LSTM Regression ---")
    compare_to_benchmark(pv_reg,data.loc[idx_test])
    plot_strategy_returns(pv_reg, title="LSTM Regression Strategy Returns")
    results['LSTM Regression'] = pv_reg

    #Classification 
    print(f"\n{'='*40}")
    print("LSTM Classification")
    print(f"{'='*40}")

    lstm_cls = LSTMClassifier(input_size=n_features,hidden_size=hidden_size,num_layers=num_layers, dropout=dropout)
    lstm_cls = train_lstm(lstm_cls, X_train, y_class_train, task='classification',epochs=epochs, batch_size=batch_size,
                           learning_rate=learning_rate/2)

    signals_cls = predict_lstm(lstm_cls, X_test, task='classification')

    accuracy = accuracy_score(y_class_test, signals_cls)
    print(f"Directional Accuracy: {accuracy:.4f}  (random chance = 0.50)")

    df_test2 = data.loc[idx_test].copy()
    df_test2['signal'] = signals_cls
    pv_cls = backtest(df_test2)
    print("\n--- LSTM Classification ---")
    compare_to_benchmark(pv_cls, data.loc[idx_test])
    plot_strategy_returns(pv_cls, title="LSTM Classification Strategy Returns")
    results['LSTM Classification'] = pv_cls

    return results,lstm_reg,lstm_cls