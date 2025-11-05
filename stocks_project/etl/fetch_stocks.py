# fetch_stocks.py
"""
Coleta preços históricos via yfinance e salva os dados brutos em SQLite.
"""
import yfinance as yf
import sqlite3
import os
from pathlib import Path
import pandas as pd

DB_PATH = Path("database/stocks.db")
TICKERS = ["VALE3.SA", "PETR4.SA"]  # altere para o que você quiser
PERIOD = None  # usar start/end se preferir
START_DATE = "2018-01-01"
END_DATE = "2024-07-20"
INTERVAL = "1d"

def create_database():
    os.makedirs(DB_PATH.parent, exist_ok=True)
    # cria arquivo se não existir
    DB_PATH.touch(exist_ok=True)
    print(f"Banco criado/confirmado em: {DB_PATH}")

def save_raw_data(df: pd.DataFrame, ticker: str):
    conn = sqlite3.connect(DB_PATH)
    try:
        # garante que index de datas vira coluna
        df = df.copy()
        df.index.name = "Date"
        df.reset_index(inplace=True)
        # adiciona coluna do ticker
        df["Ticker"] = ticker
        table_name = ticker.replace(".", "_")
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        print(f"Dados salvos: {table_name} ({len(df)} linhas)")
    finally:
        conn.close()

def fetch_stock_data(ticker: str, start=START_DATE, end=END_DATE, interval=INTERVAL):
    print(f"Baixando {ticker} de {start} até {end} ...")
    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
    if df is None or df.empty:
        print(f"Nenhum dado retornado para {ticker}")
        return None
    return df

def main():
    create_database()
    for ticker in TICKERS:
        df = fetch_stock_data(ticker)
        if df is not None:
            save_raw_data(df, ticker)

if __name__ == "__main__":
    main()