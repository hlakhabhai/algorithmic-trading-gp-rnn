import yfinance as yf
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt
import numpy as np
from data.loader import load_data
from strategies.gp_strategy import run_gp_strategy
from strategies.strategies import rsi_strategy, bollinger_strategy, random_strategy, basic_bollinger_rsi_hybrid
from features.gp_features import prepare_features, train_test_split, scale_features
from backtesting.engine import backtest
from strategies.indicators import calculate_rsi, bollinger_bands, ma_crossover
from strategies.lstm_strategy import run_lstm_strategy
from evaluation.analysis import analyse_performance, get_performance_metrics
from evaluation.statistics import (statistical_significance_test, 
                                    aggregate_returns, 
                                    test_gaussianity,
                                    check_gaussianity_all_frequencies)
from visualisation.plots import plot_stock_moving_averages, plot_random_vs_strategy, plot_gp_strategy, plot_strategy_returns, plot_all_strategies_comparison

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
    analyse_performance(portfolio_values_rsi, data_rsi)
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


    # ── Classical strategies ──────────────────────────────────────────────────
    print("Running classical strategies...")
    portfolio_values_ma,  data_ma  = run_ma_strategy(50, 200)
    portfolio_values_rsi, data_rsi = run_rsi_strategy()
    portfolio_values_bb,  data_bb  = run_bollinger_strategy()
    portfolio_values_hybrid, data_hybrid = run_basic_bollinger_rsi_hybrid_strategy()

    # ── Buy and hold benchmark ────────────────────────────────────────────────
    data_full = load_data()
    bh_returns = (data_full['price'] / data_full['price'].iloc[0]) * 10000
    portfolio_values_bh = bh_returns.tolist()

    # ── GP strategies ─────────────────────────────────────────────────────────
    start = perf_counter()
    results_gp, gpr_rbf, gpr_matern, gpc_rbf, gpc_matern = run_gp_strategy(load_data())
    end = perf_counter()
    print(f"GP strategy execution time: {end - start:.2f} seconds")

    # ── LSTM strategies ───────────────────────────────────────────────────────
    start = perf_counter()
    results_lstm, lstm_reg, lstm_cls = run_lstm_strategy(load_data())
    end = perf_counter()
    print(f"LSTM strategy execution time: {end - start:.2f} seconds")

    # ── Gaussianity check on GP classification returns ────────────────
    print("\nChecking return distribution across frequencies...")
    gaussianity_results, all_non_gaussian = check_gaussianity_all_frequencies(
        results_gp['RBF Classification']
    )

    # ── Statistical significance test ─────────────────────────────────
    # Use test period data to match portfolio length
    data_test_period = data_full.iloc[-len(results_gp['RBF Classification']):]

    random_returns, random_sharpe_ratios, p_values = statistical_significance_test(
        data_test_period, results_gp['RBF Classification']
    )
    print(f"\nMonte Carlo empirical p-values (GP RBF Classification):")
    print(f"  Total Return p-value: {p_values['Total Return']}")
    print(f"  Sharpe Ratio p-value: {p_values['Sharpe Ratio']}")

    plot_random_vs_strategy(
        random_returns,
        get_performance_metrics(results_gp['RBF Classification'])["Total Return"],
        title="Total Return: Random Simulations vs GP RBF Classification",
        xlabel="Total Return"
    )

    # ── Combined comparison — classical strategies (full period) ──────────────
    plot_all_strategies_comparison({
        "Buy & Hold":        portfolio_values_bh,
        "MA (50/200)":       portfolio_values_ma,
        "RSI":               portfolio_values_rsi,
        "Bollinger Bands":   portfolio_values_bb,
        "Hybrid (BB+RSI)":   portfolio_values_hybrid,
    }, title="Classical Strategies vs Buy & Hold (2000-2025)")

    # ── Combined comparison — all ML strategies (test period only) ───────────
    # GP and LSTM only cover the test period so compare them separately
    plot_all_strategies_comparison({
        "GP RBF Regression":       results_gp['RBF Regression'],
        "GP Matern Regression":    results_gp['Matern Regression'],
        "GP RBF Classification":   results_gp['RBF Classification'],
        "GP Matern Classification":results_gp['Matern Classification'],
        "LSTM Regression":         results_lstm['LSTM Regression'],
        "LSTM Classification":     results_lstm['LSTM Classification'],
    }, title="GP vs LSTM Strategies — Test Period (2020-2025)")