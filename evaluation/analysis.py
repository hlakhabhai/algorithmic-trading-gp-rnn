import numpy as np
import pandas as pd
from evaluation.metrics import calculate_total_return, calculate_annualised_return, calculate_max_drawdown, calculate_shapre_ratio

def get_performance_metrics(portfolio_values):
    if not portfolio_values or len(portfolio_values) <= 1:
        return {
            "Total Return": 0.0,
            "Annualised Return": 0.0,
            "Max Drawdown": 0.0,
            "Sharpe Ratio": 0.0
        }
    num_days = len(portfolio_values)

    total_return = calculate_total_return(portfolio_values)
    annualised_return = calculate_annualised_return(total_return, num_days)
    max_drawdown = calculate_max_drawdown(portfolio_values)
    sharpe_ratio = calculate_shapre_ratio(portfolio_values)

    return {
        "Total Return": total_return,
        "Annualised Return": annualised_return,
        "Max Drawdown": max_drawdown,
        "Sharpe Ratio": sharpe_ratio
    }


def analyse_performance(portfolio_values,data,start_date=None,end_date=None):
    if start_date and end_date:
        start_index = data.index.get_loc(start_date)
        end_index = data.index.get_loc(end_date)
        time_window_portfolio = portfolio_values[start_index:end_index+1]
        num_days = len(time_window_portfolio)
    elif start_date:
        start_index = data.index.get_loc(start_date)
        time_window_portfolio = portfolio_values[start_index: ]
        num_days = len(time_window_portfolio)    
    elif end_date:
        end_index = data.index.get_loc(end_date)
        time_window_portfolio = portfolio_values[ :end_index]
        num_days = len(time_window_portfolio)
    else:
        time_window_portfolio = portfolio_values
        num_days = len(time_window_portfolio)

    metrics = get_performance_metrics(time_window_portfolio)
    total_return = metrics["Total Return"]
    annualised_return = metrics["Annualised Return"]
    max_drawdown = metrics["Max Drawdown"]
    sharpe_ratio = metrics["Sharpe Ratio"]

    print("Performance metrics for time window:\n")
    if start_date and end_date:
        print(f"Date range:{start_date} to {end_date}")
    elif start_date:
        print(f"Date range:{start_date} to end")
    elif end_date:
        print(f"Date range: beginning to {end_date}")
    else:
        print("Date range: entire period specified")
    
    print(f"Total return: {total_return:.2%}")
    print(f"Annualised return: {annualised_return:.2%}")
    print(f"Max drawdown:{max_drawdown:.2%}")
    print(f"Sharpe Ratio:{sharpe_ratio:.2f}")


def compare_to_benchmark(portfolio_values, data):
    benchmark_return =(data['price'].iloc[-1]/ data['price'].iloc[0])-1
    strategy_return = get_performance_metrics(portfolio_values)["Total Return"]

    print(f"Strategy Total Return: {strategy_return:.2%}")
    print(f"Buy-Hold Return:       {benchmark_return:.2%}")
    print(f"Alpha:                 {strategy_return-benchmark_return: .2%}")

