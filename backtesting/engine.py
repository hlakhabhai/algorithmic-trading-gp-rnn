def backtest(data,init_cash=10000,transactional_cost=0.001):
    df = data.copy()
    returns = df["price"].pct_change().fillna(0)
    signal = df["signal"].shift(1).fillna(0)
    strategy_returns = signal * returns 
    strategy_returns -= transactional_cost * signal.diff().abs().fillna(0)
    cumulative_returns = (1+strategy_returns).cumprod()
    portfolio = init_cash * cumulative_returns
    return portfolio.tolist()

    