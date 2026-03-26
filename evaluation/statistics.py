import pandas as pd
import numpy as np
from scipy.stats import shapiro
from evaluation.analysis import get_performance_metrics
from strategies.strategies import random_strategy
from backtesting.engine import backtest


def test_gaussianity(returns, a=0.05):
    """
    Shapiro-Wilk test for gaussianity/normality.
    Null hypothesis:the data is normally distributed
    If p>alpha: fail to reject null -> Gaussian
    If p <alpha: reject null -> Non-Gaussian
    """
    stat, p_value = shapiro(returns)
    conclusion = "Gaussian" if p_value > a else "Non-Gaussian"
    print(f"Shapiro-Wilk: Statistic={stat:.4f}, p-value={p_value:.7f} -> {conclusion}")
    return stat, p_value, conclusion


def aggregate_returns(portfolio_values, frequency='ME'):
    """
    Aggregate daily portfolio returns to a lower frequency
    
    frequencies such as:
        'W'  = weekly
        'ME' = monthly end
    
    The date index is reconstructed from 2000-01-01 as portfolio_values
    is a plain list with no date data attached.
    """
    returns = pd.Series(portfolio_values).pct_change().dropna()
    returns.index = pd.date_range(start='2000-01-01', 
                                   periods=len(returns), freq='D')
    return returns.resample(frequency).mean().dropna()


def check_gaussianity_all_frequencies(portfolio_values, alpha=0.05):
    """
    CLT (Central Limit Theorem) predicts that aggregating i.i.d. random variables
    over longer horizons produces distributions closer to Gaussian.
    
    Daily returns are known to be non-Gaussian (fat tails, skewness).
    Weekly/monthly aggregation should move towards Gaussianity if CLT holds
    
    If ALL frequencies are shown to be non-Gaussian, parametric tests (t-test) are
    invalid and we must use non-parametric alternatives to test for stastical significance.
    """
    print("\n-------------- Gaussianity Tests ------------------")

    # Daily
    daily_returns = pd.Series(portfolio_values).pct_change().dropna()
    print("Daily returns:")
    _, p_daily, conclusion_daily = test_gaussianity(daily_returns, alpha)

    # Weekly
    weekly_returns = aggregate_returns(portfolio_values, frequency='W')
    print("Weekly returns:")
    _, p_weekly, conclusion_weekly = test_gaussianity(weekly_returns, alpha)

    # Monthly
    monthly_returns = aggregate_returns(portfolio_values, frequency='ME')
    print("Monthly returns:")
    _, p_monthly, conclusion_monthly = test_gaussianity(monthly_returns, alpha)

    results = {
        'daily':   conclusion_daily,
        'weekly':  conclusion_weekly,
        'monthly': conclusion_monthly
    }

    all_non_gaussian = all(v == "Non-Gaussian" for v in results.values())

    if all_non_gaussian:
        print("\n- All frequencies Non-Gaussian.")
        print("- CLT aggregation did not produce Gaussian returns.")
        print("- Parametric tests (t-test) are invalid.")
        print("- Non-parametric tests required (Mann-Whitney U).")
    else:
        gaussian_freqs = [k for k, v in results.items() if v == "Gaussian"]
        print(f"\n- Gaussian at: {gaussian_freqs}.")
        print("- Parametric tests valid at those frequencies.")

    print(f"\n{'-'*30}")
    return results, all_non_gaussian


def statistical_significance_test(data, strategy_portfolio, n_simulations=5000):
    """
    Monte Carlo empirical p-value test.
    
    Non-parametric by construction, makes no distributional assumptions
    Generates n_simulations random strategies on the same data and computes
    what fraction beat the actual strategy
    
    p-value interpretation:
        p = 0.0  -> no random simulation beat the strategy (very statistically significant)
        p = 0.05 -> 5% of random simulations beat it (significant at 5% level)
        p = 0.5  -> strategy is indistinguishable from random.
    """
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
    p_total  = np.sum(np.array(random_total_returns) >= 
                      strategy_metrics["Total Return"]) / n_simulations
    p_sharpe = np.sum(np.array(random_sharpe_ratios) >= 
                      strategy_metrics["Sharpe Ratio"]) / n_simulations

    empirical_p_values = {
        "Total Return": p_total,
        "Sharpe Ratio": p_sharpe
    }

    return random_total_returns, random_sharpe_ratios, empirical_p_values


