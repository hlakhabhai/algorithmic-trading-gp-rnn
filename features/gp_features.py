import numpy as np
from strategies.indicators import calculate_rsi, bollinger_bands, ma_crossover
from sklearn.preprocessing import StandardScaler

def prepare_features(data):
    df = data.copy()
    #log returns
    df['return'] = np.log(df['price'] / df['price'].shift(1))

    #indicators
    df = calculate_rsi(df)
    df = bollinger_bands(df)
    df = ma_crossover(df)
    
    
    df['ma_spread'] = (df['MA_short'] - df['MA_long'])/ df['price']
    df['bollinger_z'] = (df['price'] - df['MA']) / df['STD']
    
    #next day return
    df['y'] = df['return'].shift(-1)
    
    #drop columns and NaNs
    df = df.drop(columns=['MA_short', 'MA_long', 'MA', 'STD', 'signal','Upper_Band', 'Lower_Band'])
    df = df.dropna()
    X = df[['RSI', 'ma_spread', 'bollinger_z','return']].values
    y = df['y'].values



    return X, y,df.index

def train_test_split(X, y, indices, test_size=0.2):
    split_index = int(len(X) * (1-test_size))
    X_train=X[:split_index]
    X_test = X[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    indices_train = indices[:split_index]
    indices_test = indices[split_index:]
    return X_train, X_test, y_train, y_test, indices_train, indices_test

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled= scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler