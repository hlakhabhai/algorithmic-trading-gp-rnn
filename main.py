import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np

def load_data():

    data = yf.download("^GSPC", start="2000-01-01", end="2025-01-01")
    data = data[['Close']]
    data.rename(columns={'Close': 'price'}, inplace=True)
    data = data.dropna()
    return data


def calculate_rsi(data,rsi_period=14):
    df = data.copy()
    delta = df['price'].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(span=rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(span=rsi_period, adjust=False).mean()

    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    df = df.dropna()
    return df

def rsi_strategy(data, buy_threshold=30, sell_threshold=70):
    df = data.copy()
    df['signal'] = 0

    df.loc[(df['RSI'] > buy_threshold) & (df['RSI'].shift(1) <= buy_threshold), 'signal'] = 1


    df.loc[(df['RSI'] < sell_threshold) & (df['RSI'].shift(1) >= sell_threshold), 'signal'] = -1

    return df

def bollinger_bands(data,window=20,num_std=2):
    df = data.copy()
    df['MA'] =df['price'].rolling(window).mean()
    df['STD'] =df['price'].rolling(window).std()

    df['Upper_Band'] = df['MA']+(df['STD'] *num_std)
    df['Lower_Band'] = df['MA']-(df['STD'] *num_std)
    df = df.dropna()
    
    return df

def bollinger_strategy(data):
    df = data.copy()
    df = df.dropna()
    df['signal']=0
    
    df.loc[df['price']<df['Lower_Band'],'signal'] = 1
    df.loc[df['price']>df['Upper_Band'],'signal'] = -1
    
    return df

def ma_crossover(data,short=20,long=50):
    df = data.copy()
    df['MA_short'] = df['price'].rolling(20).mean()
    df['MA_long'] = df['price'].rolling(50).mean()
    df['signal'] = 0
    df = df.dropna()
    df.loc[df['MA_short']>df['MA_long'],'signal'] = 1
    df.loc[df['MA_short']<df['MA_long'],'signal'] = -1
    return df




def backtest(data,init_cash=10000,transactional_cost=0.001):
    shares = 0
    cash = init_cash
    portfolio = []
    for day in data.index:
        price = data.loc[day,'price'].item()
        signal = data.loc[day,'signal'].item()
        if signal == 1 and cash >= price*(1+transactional_cost):
            cash -= price*(1+transactional_cost)
            shares +=1
        elif signal ==-1 and shares >0:
            cash += shares * price
            cash -= shares * price * transactional_cost
            shares =0
        portfolio_val = cash + shares * price
        portfolio.append(portfolio_val)
    return portfolio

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



data = load_data()

data_ma = data.copy()
print("Data loaded successfully:")
print(f"{data_ma.head()}\n")

data_ma = ma_crossover(data_ma)
print("MA and signals added:")
print(f"{data_ma[['price','MA_short','MA_long','signal']].head()} \n")

portfolio_values_ma = backtest(data_ma)
print(f"MA Backtest complete, portfolio has {len(portfolio_values_ma)} daily values\n")


print(f"First 5 portfolio values:{portfolio_values_ma[:5]}")
print(f"Last 5 portfolio values:{portfolio_values_ma[-5:]}\n")

analyse_performance(portfolio_values_ma,data_ma)
print()
print("Generating plots:")

plot_stock_moving_averages(data_ma)


#----------------------

data_rsi = data.copy()
data_rsi = calculate_rsi(data_rsi)
data_rsi = rsi_strategy(data_rsi)

print(data_rsi[['price', 'RSI', 'signal']].tail(10))
portfolio_values_rsi = backtest(data_rsi)

analyse_performance(portfolio_values_rsi, data)



