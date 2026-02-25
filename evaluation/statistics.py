import pandas as pd
import numpy as np
from scipy.stats import shapiro
from evaluation.analysis import get_performance_metrics
from strategies.strategies import random_strategy, rsi_strategy, bollinger_strategy
from backtesting.engine import backtest

def statistical_significance_test(data,strategy_portfolio,n_simulations=5000):
    random_total_returns = []
    random_sharpe_ratios = []
    for _ in range(n_simulations):
        data_random_sim = data.copy()
        data_random_sim = random_strategy(data_random_sim)
        portfolio_values_random_sim = backtest(data_random_sim)
        metrics = get_performance_metrics(portfolio_values_random_sim)
        random_total_returns.append(metrics["Total Return"])
        random_sharpe_ratios.append(metrics["Sharpe Ratio"])
    
    strategy_metrics = get_performance_metrics(strategy_portfolio)
    p_total = np.sum(np.array(random_total_returns) >= strategy_metrics["Total Return"]) / n_simulations
    p_sharpe = np.sum(np.array(random_sharpe_ratios) >= strategy_metrics["Sharpe Ratio"]) / n_simulations

    empirical_p_values = {
        "Total Return": p_total,
        "Sharpe Ratio": p_sharpe
    }

    #print(f"\n First 5 total returns from random simulations: {random_total_returns[:5]}")
    #print(f"\n First 5 Sharpe ratios from random simulations: {random_sharpe_ratios[:5]}")
    return random_total_returns, random_sharpe_ratios, empirical_p_values


def aggregate_returns(portfolio_values,frequency='W'):
    returns = pd.Series(portfolio_values).pct_change().dropna()
    returns.index = pd.date_range(start='2000-01-01', periods=len(returns),freq='D')
    aggregated = returns.resample(frequency).mean().dropna()
    return aggregated

def test_gaussianity(returns, a=0.05):
    stat, p_value = shapiro(returns)
    conclusion = "Gaussian" if p_value > a else "Non-Gaussian"
    print(f"Shapiro-Wilk Test: Statistic={stat:.3f}, p-value={p_value:.7f} -> {conclusion}")
    return stat, p_value, conclusion