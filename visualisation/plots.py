import matplotlib.pyplot as plt
import seaborn as sns
import os 

os.makedirs("plots",exist_ok=True)

def plot_stock_moving_averages(data,start_date=None,end_date=None):
    if start_date and end_date:
        plot_data = data.loc[start_date:end_date]
    elif start_date:
        plot_data = data.loc[start_date:]
    elif end_date:
        plot_data = data.loc[:end_date]
    else:
        plot_data = data

    plt.plot(plot_data.index,plot_data['price'],label='Price')
    plt.plot(plot_data.index,plot_data['MA_short'],label='Short MA')
    plt.plot(plot_data.index,plot_data['MA_long'],label='Long MA')
    plt.title('Stock Price and Moving Averages')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.savefig("plots/stock_moving_averages.png", dpi=150, bbox_inches='tight')
    plt.show()

def plot_random_vs_strategy(random_values, strategy_value, title="Random vs Strategy",xlabel="Metric"):
    plt.figure(figsize=(10,6))
    sns.histplot(random_values,kde=True,bins=50,color='blue',label='Random Simulations')
    plt.axvline(strategy_value,color='red',linestyle='--',label=f'Strategy Value:{strategy_value:.7f}')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True,linestyle='--',alpha=0.7)
    filename = title.lower().replace(" ", "_").replace(":", "").replace("/", "_")
    plt.savefig(f"plots/{filename}.png", dpi=150, bbox_inches='tight')
    plt.show()


def plot_gp_strategy(idx_test,y_test, y_pred, y_std,cumulative_market, cumulative_strategy, label=""):
    plt.figure(figsize=(14,5))
    plt.plot(idx_test, y_test, label="Actual Returns")
    plt.plot(idx_test, y_pred, label="Predicted Returns")
    plt.fill_between(idx_test, y_pred - y_std, y_pred + y_std,alpha=0.3, label="Uncertainty")
    plt.title(f"GP {label} Predictions with Uncertainty")
    plt.legend()
    plt.savefig(f"plots/gp_{label.lower().strip()}_predictions.png", 
                dpi=150, bbox_inches='tight')
    plt.show()

    plt.figure(figsize=(14,5))
    plt.plot(idx_test, cumulative_market, label="Market (Buy & Hold)")
    plt.plot(idx_test, cumulative_strategy, label=f"GP {label} Strategy")
    plt.title(f"GP {label} Cumulative Returns vs Market")
    plt.legend()
    plt.savefig(f"plots/gp_{label.lower().strip()}_cumulative_returns.png", 
                dpi=150, bbox_inches='tight')
    plt.show()

def plot_strategy_returns(portfolio_values, title="Strategy Returns",dates=None):
    plt.figure(figsize=(14,5))
    if dates is not None:
        plt.plot(dates,portfolio_values, label="Portfolio Value")
        plt.xlabel("Date")
    else:
        plt.plot(portfolio_values,label="Portfolio Value")
        plt.xlabel("Time (days)")
    
    plt.title(title)
    plt.ylabel("Portfolio Value  (£)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    filename = title.lower().replace(" ", "_").replace(":", "").replace("/", "_")
    plt.savefig(f"plots/{filename}.png", dpi=150, bbox_inches='tight')
    plt.show()

def plot_all_strategies_comparison(strategy_dict, title ="Strategy Comparison"):
    """
    Plot all strategies on one chart for direct easy comparison.
    """
    plt.figure(figsize=(16,7))
    for label, portfolio_values in strategy_dict.items():
        plt.plot(portfolio_values,label=label)

    plt.title(title)
    plt.xlabel("Time (Days)")
    plt.ylabel("Portfolio values (£)")
    plt.legend(loc="upper left",fontsize=8)
    plt.grid(True,linestyle='--',alpha=0.7)
    plt.axhline(y=10000,color='black',linestyle=':', alpha=0.5, label="Initial capital")
    plt.tight_layout()
    filename = title.lower().replace(" ", "_").replace(":", "").replace("/", "_")
    plt.savefig(f"plots/{filename}.png", dpi=150, bbox_inches='tight')
    plt.show()

