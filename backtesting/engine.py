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
