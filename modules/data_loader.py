import yfinance as yf
import pandas as pd


def get_ticker(symbol, market):
    """
    Convert user input into a Yahoo Finance ticker.
    """

    symbol = symbol.strip().upper()

    if market == "Indian Stock Market (NSE)":
        if not symbol.endswith(".NS"):
            symbol = symbol + ".NS"

    elif market == "Indian Stock Market (BSE)":
        if not symbol.endswith(".BO"):
            symbol = symbol + ".BO"

    return symbol


def fetch_stock_data(symbol, market, period="5y"):
    """
    Download historical stock market data.
    """

    ticker = get_ticker(symbol, market)

    try:
        df = yf.download(
            ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if df.empty:
            return None, ticker

        # Handle Yahoo Finance MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.loc[:, ~df.columns.duplicated()]

        required = ["Open", "High", "Low", "Close", "Volume"]

        if not all(col in df.columns for col in required):
            return None, ticker

        df = df[required].copy()
        df = df.dropna(subset=["Close"])

        if df.empty:
            return None, ticker

        return df, ticker

    except Exception as error:
        print(f"Data download error: {error}")
        return None, ticker