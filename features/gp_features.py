import numpy as np
from strategies.indicators import calculate_rsi, bollinger_bands, ma_crossover
from sklearn.preprocessing import StandardScaler

def prepare_features(data):
    """
    Generate feature matrix & targets from raw price data

    Features are all derived from historical price data, includes:
    -Log returns and lagged returns
    - Technical indicators (RSI,Bollinger bands, MA Crossover)
    - Volatility and momentum measures

    Targets:
    - y: next-day return prediction (regression)
    - y_class: direction of return (classification - is predicted price going to increase or decrease?)
    """
    df = data.copy()
    #log returns
    df['return'] = np.log(df['price'] / df['price'].shift(1))

    #indicators
    df = calculate_rsi(df)
    df = bollinger_bands(df)
    df = ma_crossover(df)
    
    #derived features from indicators
    df['ma_spread'] = (df['MA_short'] - df['MA_long'])/ df['price']
    df['bollinger_z'] = (df['price'] - df['MA']) / df['STD']

    #lagged returns
    for lag in [1,2,3,5,10]:
        df[f"return_lag_{lag}"] = df['return'].shift(lag)
    
    #rolling volatility measures
    df['volatility_5'] = df['return'].rolling(5).std()
    df['volatility_20'] = df['return'].rolling(20).std()

    #volatility ratio (short term vs long term)
    df['vol_ratio'] = df['volatility_5']/df['volatility_20']

    #momentum features over different periods
    for window in [5,10,20]:
        df[f"momentum_{window}"] = df['price'].pct_change(window)

    # Target: next day return
    df['y'] = df['return'].shift(-1)
    
    #drop redundant columns and NaNs
    df = df.drop(columns=['MA_short', 'MA_long', 'MA', 'STD', 'signal','Upper_Band', 'Lower_Band'])
    df = df.dropna()
    
    #Defined feature matrix
    X = df[['RSI', 'ma_spread', 'bollinger_z','return','return_lag_1','return_lag_2','return_lag_3','return_lag_5','return_lag_10','volatility_5','volatility_20','vol_ratio','momentum_5','momentum_10','momentum_20']].values
    
    # Targets:
    y = df['y'].values
    y_class = np.sign(y) #Directions -1, 0 and 1



    return X, y, y_class,df.index

def train_test_split(X, y,y_class, indices, test_size=0.2):
    """
    Time series split with no shuffling to avoid look ahead bias.
    """

    split_index = int(len(X) * (1-test_size))
    X_train=X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    y_class_train = y_class[:split_index]
    y_class_test = y_class[split_index:]

    indices_train = indices[:split_index]
    indices_test = indices[split_index:]
    return X_train, X_test, y_train, y_test,y_class_train, y_class_test, indices_train, indices_test

def scale_features(X_train, X_test):
    """
    Standardise features using training data statistics,
    to prevent dominance of large scale features drowning out other features.
    """
    scaler = StandardScaler()
    X_train_scaled= scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


