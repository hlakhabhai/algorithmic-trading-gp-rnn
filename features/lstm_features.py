import numpy as np
from sklearn.preprocessing import StandardScaler
from strategies.indicators import calculate_rsi, bollinger_bands, ma_crossover


def prepare_lstm_sequences(data, sequence_length=20):
    """
    Prepare sequential feature data for LSTM Models.
    Each sample consists of rolling window of past observations
    (sequence_length timesteps) used to predict next timestep.

    20 days as default is chosen to approximate one trading month,
    a good middle ground/balance of short-term signal capture with model tractability
    """
    df = data.copy()

    #Same features as GP to allow for direct comparison between probabilistic (GP)
    #and deep learning (LSTM) appraoches  
    df['return'] = np.log(df['price'] / df['price'].shift(1))
    df = calculate_rsi(df)
    df = bollinger_bands(df)
    df = ma_crossover(df)

    df['ma_spread']= (df['MA_short']-df['MA_long'])/df['price']
    df['bollinger_z'] = (df['price']-df['MA'])/df['STD']

    for lag in [1, 2, 3, 5, 10]:
        df[f'return_lag_{lag}'] = df['return'].shift(lag)

    df['volatility_5']= df['return'].rolling(5).std()
    df['volatility_20'] = df['return'].rolling(20).std()
    df['vol_ratio'] =df['volatility_5']/df['volatility_20']

    for window in [5, 10, 20]:
        df[f'momentum_{window}']=df['price'].pct_change(window)

    #Targets 
    df['y']= df['return'].shift(-1)  #regression: next day return
    df['y_class']= np.sign(df['y']) #classification: direction

    df = df.drop(columns=['MA_short', 'MA_long', 'MA', 'STD',
                           'signal', 'Upper_Band', 'Lower_Band'])
    df = df.dropna()

    feature_cols = ['RSI', 'ma_spread', 'bollinger_z', 'return',
                    'return_lag_1', 'return_lag_2', 'return_lag_3',
                    'return_lag_5', 'return_lag_10', 'volatility_5',
                    'volatility_20', 'vol_ratio', 'momentum_5',
                    'momentum_10', 'momentum_20']

    X_raw= df[feature_cols].values
    y = df['y'].values
    y_class = df['y_class'].values
    indices=df.index

    #Building rolling sequences:
    #each input = past 'sequence_length' timestepss
    #target = next timestep.
    X_seq, y_seq, y_class_seq, idx_seq = [], [], [], []
    for i in range(sequence_length, len(X_raw)):
        X_seq.append(X_raw[i - sequence_length:i]) # shape:(20, 15)
        y_seq.append(y[i])
        y_class_seq.append(y_class[i])
        idx_seq.append(indices[i])

    return (np.array(X_seq),np.array(y_seq),np.array(y_class_seq), np.array(idx_seq))


def split_and_scale_lstm(X, y, y_class, indices, test_size=0.2):
    """
    Chronological 80/20 train-test split with feature scaling.
    Scaling is applied across sall timesteps per feature using only training data
    to avoid data leakage. Data must be reshaped to 2d for scaling and then
    restored to 3d for input into LSTM..
    """
    split = int(len(X) * (1 - test_size))

    X_train, X_test= X[:split], X[split:]
    y_train, y_test= y[:split], y[split:]
    y_class_train, y_class_test = y_class[:split],y_class[split:]
    idx_train, idx_test = indices[:split],indices[split:]

    #Reshape to 2D: (samples * timesteps, features)
    n_train, n_steps, n_features = X_train.shape
    n_test= X_test.shape[0]

    scaler = StandardScaler()

    #Fit only on training data to prevent leakage
    X_train_2d = X_train.reshape(-1, n_features)
    X_test_2d = X_test.reshape(-1, n_features)

    X_train_scaled = scaler.fit_transform(X_train_2d).reshape(n_train, n_steps, n_features)
    X_test_scaled = scaler.transform(X_test_2d).reshape(n_test, n_steps, n_features)

    return (X_train_scaled,X_test_scaled,y_train, y_test, y_class_train, y_class_test,
            idx_train, idx_test, scaler)