import matplotlib.pyplot as plt
import seaborn as sns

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
    plt.show()


def plot_gp_strategy(idx_test, y_test, y_pred, y_std, cumulative_market, cumulative_strategy):
    plt.figure(figsize=(14,5))
    plt.plot(idx_test, y_test, label="Actual")
    plt.plot(idx_test, y_pred, label="Predicted")
    plt.fill_between(
        idx_test,
        y_pred - y_std,
        y_pred + y_std,
        alpha=0.3
    )
    plt.title("GP Predictions with Uncertainty")
    plt.legend()
    plt.show()


    plt.figure(figsize=(14,5))
    plt.plot(idx_test, cumulative_market, label="Market (Buy & Hold)")
    plt.plot(idx_test, cumulative_strategy, label="Uncertainty-Filtered Strategy")
    plt.title("Cumulative Returns")
    plt.legend()
    plt.show()


def plot_strategy_returns(strategy_returns, title="Strategy Returns"):
    plt.figure(figsize=(14,5))
    plt.plot(strategy_returns, label="Strategy Returns")
    plt.title(title)
    plt.xlabel("Time (days)")
    plt.ylabel("Return")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()