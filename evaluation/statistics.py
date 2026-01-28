from evaluation.analysis import get_performance_metrics
from strategies.strategies import random_strategy, rsi_strategy, bollinger_strategy
from backtesting.engine import backtest

def statistical_significance_test(data,n_simulations=5000):
    random_total_returns = []
    random_sharpe_ratios = []
    for _ in range(n_simulations):
        data_random_sim = data.copy()
        data_random_sim = random_strategy(data_random_sim)
        portfolio_values_random_sim = backtest(data_random_sim)
        metrics = get_performance_metrics(portfolio_values_random_sim)
        random_total_returns.append(metrics["Total Return"])
        random_sharpe_ratios.append(metrics["Sharpe Ratio"])
    
    print(f"\n First 5 total returns from random simulations: {random_total_returns[:5]}")
    print(f"\n First 5 Sharpe ratios from random simulations: {random_sharpe_ratios[:5]}")
    return random_total_returns, random_sharpe_ratios


