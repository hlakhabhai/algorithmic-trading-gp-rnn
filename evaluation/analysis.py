import numpy as np
import pandas as pd
from evaluation.metrics import calculate_total_return, calculate_annualised_return, calculate_max_drawdown, calculate_shapre_ratio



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

    total_return = calculate_total_return(time_window_portfolio)
    annualised_return = calculate_annualised_return(total_return,num_days)
    max_drawdownw = calculate_max_drawdown(time_window_portfolio)
    sharpe_ratio = calculate_shapre_ratio(time_window_portfolio)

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
    print(f"Max drawdown:{max_drawdownw:.2%}")
    print(f"Sharpe Ratio:{sharpe_ratio:.2f}")



