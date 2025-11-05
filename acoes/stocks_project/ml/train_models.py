# train_models.py
"""
Carrega dados do SQLite, prepara sequências, treina LSTM para predict close price,
salva modelo e scaler, grava métricas em JSON.
"""
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
import json
import os
import re
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib

# Suprimir mensagens do TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

DB_PATH = Path("database/stocks.db")
MODEL_DIR = Path("ml/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Configurações de modelagem
TICKERS = ["VALE3_SA", "PETR4_SA"]
WINDOW_SIZE = 60
EPOCHS = 50
BATCH_SIZE = 32

def clean_column_name(col_name):
    """Limpa nomes de colunas que venham como tuplas do SQLite"""
    if isinstance(col_name, str):
        # Remove parênteses e aspas, pega apenas a primeira parte da tupla
        match = re.match(r"^\s*\('([^']+)',\s*[^)]*\)\s*$", col_name)
        if match:
            return match.group(1)
        
        # Tenta outro padrão comum
        match = re.match(r"^\(['\"]([^'\"]+)['\"],\s*[^)]*\)$", col_name)
        if match:
            return match.group(1)
        
        # Se já estiver limpo, retorna como está
        return col_name.strip()
    return str(col_name)

def check_database_structure():
    """Verifica a estrutura do banco de dados"""
    print("\n=== VERIFICANDO ESTRUTURA DO BANCO DE DADOS ===")
    conn = sqlite3.connect(DB_PATH)
    
    # Listar todas as tabelas
    tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)
    print("Tabelas no banco:", tables['name'].tolist())
    
    # Verificar estrutura de cada tabela
    for table in tables['name']:
        print(f"\n--- Estrutura da tabela {table} ---")
        structure = pd.read_sql_query(f"PRAGMA table_info({table})", conn)
        print("Estrutura:", structure)
        
        # Mostrar primeiras linhas com colunas limpas
        sample = pd.read_sql_query(f"SELECT * FROM {table} LIMIT 3", conn)
        sample_clean = sample.copy()
        sample_clean.columns = [clean_column_name(col) for col in sample.columns]
        print(f"Amostra de dados:\n{sample_clean}")
        print(f"Tipos de dados:\n{sample_clean.dtypes}")
    
    conn.close()

def load_table(ticker_table: str) -> pd.DataFrame:
    """Carrega dados da tabela com tratamento robusto para colunas"""
    print(f"Carregando tabela: {ticker_table}")
    
    conn = sqlite3.connect(DB_PATH)
    try:
        # Primeiro, verificar se a tabela existe
        cursor = conn.cursor()
        cursor.execute(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{ticker_table}'")
        if not cursor.fetchone():
            print(f"Tabela {ticker_table} não encontrada no banco!")
            return None
            
        # Carregar dados
        df = pd.read_sql_query(f"SELECT * FROM {ticker_table}", conn)
        
        if df.empty:
            print(f"Tabela {ticker_table} está vazia!")
            return None
            
        print(f"Colunas originais: {df.columns.tolist()}")
        
        # Limpar nomes das colunas
        df_clean = df.copy()
        df_clean.columns = [clean_column_name(col) for col in df.columns]
        print(f"Colunas após limpeza: {df_clean.columns.tolist()}")
        
    except Exception as e:
        print(f"Erro ao carregar tabela {ticker_table}: {str(e)}")
        return None
    finally:
        conn.close()

    # Normalizar nomes de colunas (case insensitive)
    column_mapping = {}
    for col in df_clean.columns:
        col_lower = col.lower()
        if col_lower in ["date", "data", "datetime"]:
            column_mapping[col] = "Date"
        elif col_lower in ["close", "fechamento", "close_price", "close_price"]:
            column_mapping[col] = "Close"
        elif col_lower in ["open", "abertura", "open_price"]:
            column_mapping[col] = "Open"
        elif col_lower in ["high", "maxima", "high_price", "maximum"]:
            column_mapping[col] = "High"
        elif col_lower in ["low", "minima", "low_price", "minimum"]:
            column_mapping[col] = "Low"
        elif "volume" in col_lower:
            column_mapping[col] = "Volume"
        elif "ticker" in col_lower:
            column_mapping[col] = "Ticker"
    
    # Aplicar renomeação
    df_clean.rename(columns=column_mapping, inplace=True)
    print(f"Colunas após normalização: {df_clean.columns.tolist()}")
    
    # Verificar se temos coluna Date
    if "Date" not in df_clean.columns:
        print("ERRO: Nenhuma coluna de data encontrada após normalização!")
        print("Tentando encontrar coluna de data manualmente...")
        
        # Buscar qualquer coluna que possa ser data
        for col in df_clean.columns:
            sample_value = str(df_clean[col].iloc[0]) if len(df_clean) > 0 else ""
            if any(keyword in col.lower() for keyword in ['date', 'time', 'data']) or \
               any(pattern in sample_value for pattern in ['-', '/', '202']):
                print(f"Usando coluna '{col}' como data")
                df_clean.rename(columns={col: 'Date'}, inplace=True)
                break
        else:
            print("Nenhuma coluna de data potencial encontrada!")
            return None
    
    # Verificar se temos coluna Close
    if "Close" not in df_clean.columns:
        print("ERRO: Coluna 'Close' não encontrada!")
        return None
    
    # Converter coluna Date para datetime
    try:
        df_clean["Date"] = pd.to_datetime(df_clean["Date"])
        print(f"Coluna Date convertida para datetime: {df_clean['Date'].dtype}")
    except Exception as e:
        print(f"Erro ao converter coluna Date: {str(e)}")
        print("Amostra dos valores de data:")
        print(df_clean["Date"].head())
        return None
    
    # Ordenar por data
    df_clean.sort_values("Date", inplace=True)
    df_clean.reset_index(drop=True, inplace=True)
    
    print(f"✅ Dataset carregado: {len(df_clean)} registros")
    print(f"📅 Período: {df_clean['Date'].min()} até {df_clean['Date'].max()}")
    
    return df_clean

def create_sequences(values: np.ndarray, window: int):
    X, y = [], []
    for i in range(window, len(values)):
        X.append(values[i-window:i])
        y.append(values[i, 0])  # assumindo que close é a primeira coluna no array de features
    return np.array(X), np.array(y)

def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1)  # previsão do preço de fechamento
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

def train_for_ticker(ticker_table):
    print(f"\n{'='*50}")
    print(f"=== Treinando para {ticker_table} ===")
    print(f"{'='*50}")
    
    # Verificar se o banco existe
    if not DB_PATH.exists():
        print(f"❌ ERRO: Banco de dados não encontrado em {DB_PATH}")
        return
        
    df = load_table(ticker_table)
    if df is None or df.empty:
        print("❌ Sem dados para treinamento.")
        return

    # Verificar colunas disponíveis
    available_cols = df.columns.tolist()
    print(f"📋 Colunas disponíveis: {available_cols}")
    
    # Selecionar colunas para features (priorizar Close, Open, High, Low, Volume)
    feature_cols = []
    for col in ["Close", "Open", "High", "Low", "Volume"]:
        if col in df.columns:
            feature_cols.append(col)
    
    if "Close" not in feature_cols:
        print("❌ ERRO: Coluna 'Close' não encontrada!")
        return
        
    print(f"🎯 Colunas usadas como features: {feature_cols}")

    # Preparar dados
    data = df[feature_cols].copy()
    
    # Preencher NAs
    if data.isna().any().any():
        print("🔄 Preenchendo valores NaN...")
        data = data.ffill().bfill()
    
    # Verificar se ainda há NAs
    if data.isna().any().any():
        print("⚠️  Aviso: Ainda existem valores NaN após preenchimento")
        data = data.dropna()
    
    # Converter para float
    try:
        data = data.astype(float)
        print(f"✅ Dados convertidos para float: {data.shape}")
    except Exception as e:
        print(f"❌ Erro ao converter dados para float: {str(e)}")
        print("Amostra dos dados problemáticos:")
        print(data.head())
        return

    # Normalizar com MinMax
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data.values)

    # Criar sequências
    X, y = create_sequences(scaled, WINDOW_SIZE)
    
    if len(X) == 0:
        print(f"❌ Dados insuficientes para criar sequências. Necessário mínimo de {WINDOW_SIZE + 1} registros.")
        print(f"📊 Registros disponíveis: {len(data)}")
        return

    print(f"📦 Sequências criadas: {len(X)}")
    print(f"🔢 Shape de X: {X.shape}")

    # Dividir treino/test (time-series split)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"🏋️  Treino: {len(X_train)} sequências")
    print(f"🧪 Teste: {len(X_test)} sequências")

    # Model input shape = (window_size, n_features)
    model = build_lstm_model((WINDOW_SIZE, scaled.shape[1]))

    model_name = MODEL_DIR / f"lstm_{ticker_table}.keras"
    checkpoint = ModelCheckpoint(str(model_name), save_best_only=True, monitor="val_loss", verbose=1)
    early = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

    print("🚀 Iniciando treinamento...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early],
        verbose=1
    )

    # Carregar melhor modelo salvo
    model.load_weights(str(model_name))

    # Prever (em escala)
    preds = model.predict(X_test).flatten()

    # Inverter escala somente para a coluna Close:
    def invert_scale(arr_scaled_column):
        n_features = scaled.shape[1]
        dummy = np.zeros((len(arr_scaled_column), n_features))
        dummy[:, 0] = arr_scaled_column  # Close assumed at index 0
        return scaler.inverse_transform(dummy)[:, 0]

    y_test_inv = invert_scale(y_test)
    preds_inv = invert_scale(preds)

    # Métricas
    mae = float(np.mean(np.abs(y_test_inv - preds_inv)))
    rmse = float(np.sqrt(np.mean((y_test_inv - preds_inv)**2)))
    mape = float(np.mean(np.abs((y_test_inv - preds_inv) / (y_test_inv + 1e-9))) * 100)

    metrics = {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "last_date": datetime.utcnow().isoformat(),
        "ticker": ticker_table,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "features_used": feature_cols
    }

    # Salvar scaler e métricas
    scaler_path = MODEL_DIR / f"scaler_{ticker_table}.joblib"
    joblib.dump(scaler, scaler_path)

    metrics_path = MODEL_DIR / f"metrics_{ticker_table}.json"
    with open(metrics_path, "w", encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✅ Treino finalizado para {ticker_table}")
    print("📊 Métricas:")
    print(f"   MAE: {mae:.4f}")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"💾 Modelo salvo em: {model_name}")
    print(f"📐 Scaler salvo em: {scaler_path}")
    print(f"📈 Metrics salvo em: {metrics_path}")

def main():
    print("🚀 Iniciando treinamento de modelos LSTM")
    
    # Verificar estrutura do banco primeiro
    check_database_structure()
    
    for t in TICKERS:
        train_for_ticker(t)
    
    print("\n🎯 Todos os treinamentos concluídos!")

if __name__ == "__main__":
    main()