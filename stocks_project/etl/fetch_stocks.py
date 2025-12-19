"""
Coleta preços históricos via yfinance e salva os dados brutos em SQLite.

✅ Sempre busca do início definido (START_DATE) até a data atual.
"""

import yfinance as yf
import sqlite3
import os
from pathlib import Path
import pandas as pd
from datetime import datetime

# ===============================
# CONFIGURAÇÕES
# ===============================
DB_PATH = Path("database/stocks.db")
TICKERS = ["VALE3.SA", "PETR4.SA"]  # altere os tickers aqui
START_DATE = "2024-01-01"           # Início fixo
INTERVAL = "1d"                     # diário


# ===============================
# FUNÇÕES AUXILIARES
# ===============================
def create_database():
    """Cria a pasta e o arquivo do banco, se não existirem."""
    os.makedirs(DB_PATH.parent, exist_ok=True)
    DB_PATH.touch(exist_ok=True)
    print(f"✅ Banco criado/confirmado em: {DB_PATH}")


def clean_columns(df: pd.DataFrame, ticker: str):
    """
    Padroniza as colunas para garantir a existência de
    'Date', 'Close', 'Open', 'High', 'Low', 'Volume'.
    Remove multi-índices e nomes complexos.
    """
    # Se colunas forem multi-index, achata
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(
            col, tuple) else col for col in df.columns]

    # Remove espaços dos nomes
    rename_map = {c: c.split()[0] for c in df.columns}
    df.rename(columns=rename_map, inplace=True)

    # Padroniza nomes comuns
    column_renames = {
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Adj Close": "Adj Close",
        "Volume": "Volume"
    }
    df.rename(columns=column_renames, inplace=True)

    # Garante que as colunas essenciais existam
    required_cols = ["Close", "Open", "High", "Low", "Volume"]
    for col in required_cols:
        if col not in df.columns:
            if col == "Close":
                close_candidates = [
                    c for c in df.columns if "close" in c.lower()]
                if close_candidates:
                    df.rename(
                        columns={close_candidates[0]: "Close"}, inplace=True)
                else:
                    raise ValueError(
                        f"⚠️ Nenhuma coluna 'Close' encontrada em {ticker}. "
                        f"Colunas: {list(df.columns)}"
                    )
            else:
                # Se não tiver Open/High/Low/Volume, preenche com Close
                df[col] = df["Close"]

    # Reseta o índice e adiciona Date
    df = df.copy()
    df.index.name = "Date"
    df.reset_index(inplace=True)

    # Adiciona a coluna Ticker para referência
    df["Ticker"] = ticker.replace(".", "_")

    return df


def save_raw_data(df: pd.DataFrame, ticker: str):
    """Salva os dados em uma tabela com o nome do ticker normalizado."""
    conn = sqlite3.connect(DB_PATH)
    try:
        table_name = ticker.replace(".", "_")
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        print(f"💾 Dados salvos: {table_name} ({len(df)} linhas)")
    finally:
        conn.close()


def show_sample_from_db(ticker: str):
    """Exibe as 5 primeiras linhas da tabela salva no SQLite."""
    conn = sqlite3.connect(DB_PATH)
    table_name = ticker.replace(".", "_")
    try:
        df_sample = pd.read_sql(f"SELECT * FROM {table_name} LIMIT 5", conn)
        print("\n🧾 Amostra dos dados salvos:")
        print(df_sample.head(5).to_string(index=False))
        print("-" * 80)
    except Exception as e:
        print(f"⚠️ Erro ao exibir amostra de {ticker}: {e}")
    finally:
        conn.close()


def fetch_stock_data(ticker: str, start: str, end: str, interval: str = INTERVAL):
    """
    Baixa os dados do yfinance para o período [start, end].
    """
    print(
        f"📥 Baixando {ticker} de {start} até {end} (intervalo: {interval})...")
    try:
        df = yf.download(ticker, start=start, end=end,
                         interval=interval, progress=False)
        if df is None or df.empty:
            print(
                f"⚠️ Nenhum dado retornado para {ticker}. Verifique o ticker ou datas.")
            return None
        print(
            f"✅ Dados baixados: {len(df)} registros de {df.index.min()} até {df.index.max()}")
        return df
    except Exception as e:
        print(f"❌ Erro ao baixar {ticker}: {e}")
        return None


# ===============================
# FLUXO PRINCIPAL
# ===============================
def main():
    print("🚀 Iniciando coleta de dados de ações...")
    create_database()

    # Data de hoje (sempre busca até aqui)
    today = datetime.today().strftime("%Y-%m-%d")
    print(f"📅 Coletando dados de {START_DATE} até hoje: {today}")

    for ticker in TICKERS:
        try:
            df = fetch_stock_data(ticker, start=START_DATE, end=today)
            if df is not None:
                df = clean_columns(df, ticker)
                save_raw_data(df, ticker)
                show_sample_from_db(ticker)
        except Exception as e:
            print(f"❌ Erro ao processar {ticker}: {e}")

    print("🎯 Coleta concluída! Banco está atualizado até a data de hoje.")


if __name__ == "__main__":
    main()
