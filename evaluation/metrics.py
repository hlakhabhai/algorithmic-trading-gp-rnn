import numpy as np


def calculate_total_return(portfolio_values):
    if not portfolio_values or len(portfolio_values) <=1:
        return 0.0
    return (portfolio_values[-1] - portfolio_values[0])/portfolio_values[0]

def calculate_annualised_return(total_return,num_days,trading_days_per_year=252):
    if num_days<=0:
        return 0
    return (1+total_return)**(trading_days_per_year/num_days)-1

def calculate_max_drawdown(portfolio_values):
    if not portfolio_values or len(portfolio_values) <=1:
        return 0
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (peak-portfolio_values)/ peak
    return np.max(drawdown)

def calculate_shapre_ratio(portfolio_values,risk_free_rate= 0,trading_days_per_year=252):
    if not portfolio_values or len(portfolio_values) <=1:
        return 0
    
    returns = np.diff(portfolio_values)/portfolio_values[:-1]
    if len(returns)==0:
        return 0
    excess_returns = returns-risk_free_rate / trading_days_per_year
    return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(trading_days_per_year)


