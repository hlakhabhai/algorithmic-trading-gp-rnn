import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
from data.loader import load_data
from strategies.gp_strategy import run_gp_strategy
from strategies.strategies import rsi_strategy, bollinger_strategy, random_strategy, basic_bollinger_rsi_hybrid
from features.gp_features import prepare_features, train_test_split, scale_features
from backtesting.engine import backtest
from strategies.indicators import calculate_rsi, bollinger_bands, ma_crossover
from evaluation.analysis import analyse_performance, get_performance_metrics
from evaluation.statistics import statistical_significance_test, aggregate_returns, test_gaussianity
from visualisation.plots import plot_stock_moving_averages, plot_random_vs_strategy

from time import perf_counter

def run_ma_strategy(short=20,long=50):
    data = load_data()

    data_ma = data.copy()
    #print("Data loaded successfully:")
    #print(f"{data_ma.head()}\n")

    data_ma = ma_crossover(data_ma,short,long)
    #print("MA and signals added:")
    #print(f"{data_ma[['price','MA_short','MA_long','signal']].head()} \n")

    portfolio_values_ma = backtest(data_ma)
    #print(f"MA Backtest complete, portfolio has {len(portfolio_values_ma)} daily values\n")


    #print(f"First 5 portfolio values:{portfolio_values_ma[:5]}")
    #print(f"Last 5 portfolio values:{portfolio_values_ma[-5:]}\n")
    print(f"MA Backtest complete, performance metrics:\n")
    analyse_performance(portfolio_values_ma,data_ma)
    print("\nGenerating plot:")

    plot_stock_moving_averages(data_ma)
    print("Plot generated.")

    return portfolio_values_ma, data_ma


def run_rsi_strategy():
    data = load_data()
    data_rsi = data.copy()
    data_rsi = calculate_rsi(data_rsi)
    data_rsi = rsi_strategy(data_rsi)

    #print(data_rsi[['price', 'RSI', 'signal']].tail(10))
    portfolio_values_rsi = backtest(data_rsi)
    print(f"RSI Backtest complete, performance metrics:\n")
    analyse_performance(portfolio_values_rsi, data)
    return portfolio_values_rsi, data_rsi

def run_bollinger_strategy():
    data = load_data()
    data_bb = data.copy()
    data_bb = bollinger_bands(data)
    data_bb = bollinger_strategy(data_bb)

    #print(data_bb[['price', 'Upper_Band', 'Lower_Band', 'signal']].tail(10))

    portfolio_values_bb = backtest(data_bb)
    print(f"Bollinger Bands Backtest complete, performance metrics:\n")
    analyse_performance(portfolio_values_bb, data_bb)
    return portfolio_values_bb, data_bb

def run_basic_bollinger_rsi_hybrid_strategy():
    data = load_data()
    data_hybrid = data.copy()
    data_hybrid = calculate_rsi(data_hybrid)
    data_hybrid = bollinger_bands(data_hybrid)
    data_hybrid = basic_bollinger_rsi_hybrid(data_hybrid)

    portfolio_values_hybrid = backtest(data_hybrid)
    print(f"Basic Hybrid Strategy Backtest complete, performance metrics:\n")
    analyse_performance(portfolio_values_hybrid, data_hybrid)
    return portfolio_values_hybrid, data_hybrid

if __name__ == "__main__":
    '''
    portfolio_values_bb, data_bb = run_bollinger_strategy()
    portfolio_values_ma, data_ma = run_ma_strategy(50,200)
    #portfolio_values_rsi, data_rsi = run_rsi_strategy()

    #portfolio_values_hybrid, data_hybrid = run_basic_bollinger_rsi_hybrid_strategy()
    #data = load_data()
    #total_returns_random, sharpe_ratios_random = statistical_significance_test(data)
    random_returns, random_sharpe_ratios, p_values = statistical_significance_test(data_ma, portfolio_values_ma)
    print(f"Empirical p-values: {p_values}")

    strategy_total_return = get_performance_metrics(portfolio_values_ma)["Total Return"]
    plot_random_vs_strategy(random_returns, strategy_total_return, title="Total Return: Random vs MA Strategy", xlabel="Total Return")

    # weekly_returns = aggregate_returns(portfolio_values_ma, frequency='W')
    # stat, p_value, conclusion = test_gaussianity(weekly_returns)
    # print(f"Weekly returns Gaussianity:{conclusion},p-value:{p_value:.3f}")

    monthly_returns = aggregate_returns(portfolio_values_ma, frequency='M')
    stat, p_value, conclusion = test_gaussianity(monthly_returns)
    print(f"Monthly returns Gaussianity:{conclusion},p-value:{p_value:.7f}")

    # portfolio_values_gp, data_gp, gp_model = run_gp()
    '''
    start = perf_counter()

    X,y,indices = prepare_features(load_data())
    print(X.shape)
    print(y.shape)
    print(np.isnan(X).sum())
    print(np.isnan(y).sum())
    X_train, X_test, y_train, y_test, indices_train, indices_test = train_test_split(X,y,indices)
    print(X_train.shape, X_test.shape)
    print(y_train.shape, y_test.shape)
    print(np.mean(y_train), np.std(y_train))
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    print(X_train_scaled.shape, X_test_scaled.shape)

    portfolio_values_gp, data_gp, gp_model = run_gp_strategy(load_data())

    end = perf_counter()
    print(f"GP strategy execution time: {end - start:.2f} seconds")

