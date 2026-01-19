import matplotlib.pyplot as plt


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

