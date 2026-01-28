import numpy as np
import pandas as pd




def rsi_strategy(data, low_rsi=30, high_rsi=70):
    df = data.copy()
    df['signal'] = 0

    df.loc[(df['RSI'] < low_rsi) & (df['RSI'].shift(1) >= low_rsi), 'signal'] = 1

    df.loc[(df['RSI'] > high_rsi) & (df['RSI'].shift(1) <= high_rsi), 'signal'] = -1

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


def basic_bollinger_rsi_hybrid(data):
    df = data.copy()


    df_bb = bollinger_strategy(df)
    df_rsi = rsi_strategy(df)

    df['signal'] = 0
    df.loc[(df_bb['signal'] ==1) & (df_rsi['signal'] == 1), 'signal'] = 1
    df.loc[(df_bb['signal'] == -1) & (df_rsi['signal'] ==-1), 'signal'] = -1

    return df