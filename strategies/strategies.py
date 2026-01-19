import numpy as np
import pandas as pd




def rsi_strategy(data, buy_threshold=30, sell_threshold=70):
    df = data.copy()
    df['signal'] = 0

    df.loc[(df['RSI'] > buy_threshold) & (df['RSI'].shift(1) <= buy_threshold), 'signal'] = 1


    df.loc[(df['RSI'] < sell_threshold) & (df['RSI'].shift(1) >= sell_threshold), 'signal'] = -1

    return df

def bollinger_strategy(data):
    df = data.copy()
    df = df.dropna()
    df['signal']=0
    
    df.loc[df['price']<df['Lower_Band'],'signal'] = 1
    df.loc[df['price']>df['Upper_Band'],'signal'] = -1
    
    return df



def random_strategy(data):
    df = data.copy()
    df['signal']=np.random.choice([-1,0,1],size=len(df))
    return df