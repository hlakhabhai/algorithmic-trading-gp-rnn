import yfinance as yf

def load_data():

    data = yf.download("^GSPC", start="2000-01-01", end="2025-01-01",group_by="column")
    data = data[['Close']].copy()
    data.columns = data.columns.get_level_values(0)
    data.rename(columns={'Close': 'price'}, inplace=True)
    return data.dropna()
