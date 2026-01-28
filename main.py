import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
from data.loader import load_data
from strategies.strategies import rsi_strategy, bollinger_strategy, random_strategy
from backtesting.engine import backtest
from strategies.indicators import calculate_rsi, bollinger_bands, ma_crossover
from evaluation.analysis import analyse_performance, get_performance_metrics
from evaluation.statistics import statistical_significance_test, compare_strategy_to_random
from visualisation.plots import plot_stock_moving_averages


def run_ma_strategy():
    data = load_data()

    data_ma = data.copy()
    print("Data loaded successfully:")
    print(f"{data_ma.head()}\n")

    data_ma = ma_crossover(data_ma)
    print("MA and signals added:")
    print(f"{data_ma[['price','MA_short','MA_long','signal']].head()} \n")

    portfolio_values_ma = backtest(data_ma)
    print(f"MA Backtest complete, portfolio has {len(portfolio_values_ma)} daily values\n")


    #print(f"First 5 portfolio values:{portfolio_values_ma[:5]}")
    #print(f"Last 5 portfolio values:{portfolio_values_ma[-5:]}\n")

    analyse_performance(portfolio_values_ma,data_ma)
    print()
    print("Generating plots:")

    plot_stock_moving_averages(data_ma)
    return portfolio_values_ma, data_ma


def run_rsi_strategy():
    data = load_data()
    data_rsi = data.copy()
    data_rsi = calculate_rsi(data_rsi)
    data_rsi = rsi_strategy(data_rsi)

    #print(data_rsi[['price', 'RSI', 'signal']].tail(10))
    portfolio_values_rsi = backtest(data_rsi)

    analyse_performance(portfolio_values_rsi, data)
    return portfolio_values_rsi, data_rsi

def run_bollinger_strategy():
    data = load_data()
    data_bb = data.copy()
    data_bb = bollinger_bands(data)
    data_bb = bollinger_strategy(data_bb)

    #print(data_bb[['price', 'Upper_Band', 'Lower_Band', 'signal']].tail(10))

    portfolio_values_bb = backtest(data_bb)

    analyse_performance(portfolio_values_bb, data_bb)
    return portfolio_values_bb, data_bb



if __name__ == "__main__":
    #run_ma_strategy()
    #run_rsi_strategy()
    portfolio_values_bb, data_bb = run_bollinger_strategy()
    portfolio_values_ma, data_ma = run_ma_strategy()
    portfolio_values_rsi, data_rsi = run_rsi_strategy()
    data = load_data()
    total_returns_random, sharpe_ratios_random = statistical_significance_test(data)


