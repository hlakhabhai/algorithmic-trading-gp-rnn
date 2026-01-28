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


def bollinger_bands(data,window=20,num_std=2):
    df = data.copy()
    df['MA'] =df['price'].rolling(window).mean()
    df['STD'] =df['price'].rolling(window).std()

    df['Upper_Band'] = df['MA']+(df['STD'] *num_std)
    df['Lower_Band'] = df['MA']-(df['STD'] *num_std)
    df = df.dropna()
    
    return df



def ma_crossover(data,short=20,long=50):
    df = data.copy()
    df['MA_short'] = df['price'].rolling(short).mean()
    df['MA_long'] = df['price'].rolling(long).mean()
    df['signal'] = 0
    df = df.dropna()
    df.loc[df['MA_short']>df['MA_long'],'signal'] = 1
    df.loc[df['MA_short']<df['MA_long'],'signal'] = -1
    return df