"""
Treina modelos LSTM para previsão de preços de ações.

Inclui:
- monitoramento de CPU/RAM/GPU por época
- cálculo de métricas (MAE, RMSE, MAPE, R², Pearson)
- salvamento de:
    - CSV de monitoramento: training_monitor_logs.csv
    - métricas por ativo: metrics_<ticker>.json
    - backtest por ativo: backtest_<ticker>.csv
"""

import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, Callback
import joblib
import psutil
import time
import subprocess
import json

# Suprimir mensagens de log do TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Caminhos
DB_PATH = Path("database/stocks.db")
MODEL_DIR = Path("ml/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Configurações
TICKERS = ["VALE3_SA", "PETR4_SA"]
WINDOW_SIZE = 60
EPOCHS = 20      # ajuste se quiser mais
BATCH_SIZE = 32
FUTURE_STEPS = 30

# Logs globais de monitoramento (por época)
TRAINING_MONITOR_LOGS = []


# ==========================================================
# MONITORAMENTO - CPU, RAM, GPU
# ==========================================================

def get_gpu_usage():
    """
    Usa nvidia-smi para tentar pegar uso de GPU.
    Se não tiver NVIDIA/nvidia-smi, retorna (None, None).
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        util_str, mem_str = result.stdout.strip().split(",")
        return float(util_str), float(mem_str)
    except Exception:
        return None, None


def get_resource_usage():
    """
    Retorna uso de CPU e RAM do processo atual.
    """
    proc = psutil.Process(os.getpid())
    cpu = psutil.cpu_percent(interval=0.0)
    mem_percent = proc.memory_percent()
    mem_mb = proc.memory_info().rss / (1024 * 1024)
    return cpu, mem_percent, mem_mb


class TrainingMonitorCallback(Callback):
    """
    Callback que mede tempo de cada época + CPU/RAM/GPU
    e grava tudo na lista global TRAINING_MONITOR_LOGS.
    """

    def __init__(self, ticker):
        super().__init__()
        self.ticker = ticker

    def on_train_begin(self, logs=None):
        cpu, mem_pct, mem_mb = get_resource_usage()
        gpu_util, gpu_mem = get_gpu_usage()
        print(f"\n[MONITOR] Iniciando treino para {self.ticker}")
        print(
            f"          CPU={cpu:.1f}% | RAM={mem_pct:.1f}% (~{mem_mb:.1f}MB) | "
            f"GPU={gpu_util if gpu_util is not None else 0:.1f}% "
            f"({gpu_mem if gpu_mem is not None else 0:.1f}MB)"
        )

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.perf_counter() - self.epoch_start
        cpu, mem_pct, mem_mb = get_resource_usage()
        gpu_util, gpu_mem = get_gpu_usage()
        loss = logs.get("loss")
        val_loss = logs.get("val_loss")

        global_step = len(TRAINING_MONITOR_LOGS) + 1

        TRAINING_MONITOR_LOGS.append({
            "global_step": global_step,           # linha global (1,2,3,...)
            "ticker": self.ticker,
            "epoch": epoch + 1,                  # época do modelo (1..EPOCHS)
            "time_s": elapsed,
            "cpu_percent": cpu,
            "ram_percent": mem_pct,
            "ram_mb": mem_mb,
            "gpu_util_percent": gpu_util,
            "gpu_mem_mb": gpu_mem,
            "loss": loss,
            "val_loss": val_loss,
        })

        print(
            f"[MONITOR] {self.ticker} | Época {epoch + 1} | "
            f"Tempo={elapsed:.2f}s | CPU={cpu:.1f}% | RAM={mem_pct:.1f}% "
            f"| Loss={loss:.4f} | Val Loss={val_loss:.4f}"
        )


# ==========================================================
# FUNÇÕES AUXILIARES
# ==========================================================

def load_table(table_name: str) -> pd.DataFrame:
    """
    Carrega os dados do SQLite.
    """
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    conn.close()

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df.dropna(subset=["Date"], inplace=True)
        df.sort_values("Date", inplace=True)
        df.reset_index(drop=True, inplace=True)

    return df


def create_sequences(values: np.ndarray, window: int):
    X, y = [], []
    for i in range(window, len(values)):
        X.append(values[i - window:i])
        y.append(values[i, 0])  # primeira coluna = Close
    return np.array(X), np.array(y)


def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def invert_close_from_scaled(arr_scaled: np.ndarray, scaler: MinMaxScaler, n_features: int):
    """
    Recebe um array 1D com o 'Close' escalado e faz o inverse_transform só dessa coluna,
    usando dummy features para manter o shape correto.
    """
    dummy = np.zeros((len(arr_scaled), n_features))
    dummy[:, 0] = arr_scaled  # coluna 0 = Close
    return scaler.inverse_transform(dummy)[:, 0]


# ==========================================================
# TREINO POR TICKER
# ==========================================================

def train_for_ticker(ticker: str):
    print("\n=======================================")
    print(f" Treinando modelo para {ticker}")
    print("=======================================")

    df = load_table(ticker)
    if df is None or df.empty:
        print(f"[ERRO] Tabela vazia para {ticker}")
        return

    # features usadas
    features = ["Close", "Open", "High", "Low", "Volume"]
    for col in features:
        if col not in df.columns:
            df[col] = df["Close"]
    data = df[features].astype(float)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data.values)

    X, y = create_sequences(scaled, WINDOW_SIZE)
    if len(X) == 0:
        print(f"[ERRO] Dados insuficientes para {ticker}")
        return

    # mapeia datas para cada alvo (y)
    # y[i] corresponde a df["Close"][WINDOW_SIZE + i]
    dates_for_y = df["Date"].iloc[WINDOW_SIZE:].reset_index(drop=True)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test = dates_for_y.iloc[split:]

    model = build_lstm_model((WINDOW_SIZE, scaled.shape[1]))
    model_path = MODEL_DIR / f"lstm_{ticker}.keras"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5,
                      restore_best_weights=True),
        ModelCheckpoint(str(model_path), monitor="val_loss",
                        save_best_only=True),
        TrainingMonitorCallback(ticker),
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    # --------- Avaliação no conjunto de teste ---------
    # y_test está em escala "scaled" (Close). Vamos inverter e calcular métricas.
    y_test_inv = invert_close_from_scaled(
        y_test, scaler, n_features=len(features))

    y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    y_pred_inv = invert_close_from_scaled(
        y_pred_scaled, scaler, n_features=len(features))

    mae = float(np.mean(np.abs(y_test_inv - y_pred_inv)))
    rmse = float(np.sqrt(np.mean((y_test_inv - y_pred_inv) ** 2)))
    mape = float(
        np.mean(np.abs((y_test_inv - y_pred_inv) / (y_test_inv + 1e-9))) * 100)
    r2 = float(r2_score(y_test_inv, y_pred_inv))
    pearson = float(np.corrcoef(y_test_inv, y_pred_inv)[0, 1])

    print(f"\n[MÉTRICAS - {ticker}]")
    print(f"MAE      : {mae:.4f}")
    print(f"RMSE     : {rmse:.4f}")
    print(f"MAPE (%) : {mape:.2f}")
    print(f"R²       : {r2:.4f}")
    print(f"Pearson  : {pearson:.4f}")

    # --------- Salvar scaler e métricas ---------
    joblib.dump(scaler, MODEL_DIR / f"scaler_{ticker}.joblib")

    metrics = {
        "ticker": ticker,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "pearson": pearson,
        "test_samples": int(len(y_test_inv)),
        "window_size": WINDOW_SIZE,
        "future_steps": FUTURE_STEPS,
    }

    metrics_path = MODEL_DIR / f"metrics_{ticker}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"[OK] Métricas salvas em {metrics_path}")

    # --------- Salvar BACKTEST (Real vs Previsto no tempo) ---------
    backtest_df = pd.DataFrame({
        "Date": dates_test.values,
        "Real": y_test_inv,
        "Predicted": y_pred_inv,
    })
    backtest_path = MODEL_DIR / f"backtest_{ticker}.csv"
    backtest_df.to_csv(backtest_path, index=False)
    print(f"[OK] Backtest salvo em {backtest_path}")

    print(f"[OK] Modelo e scaler salvos para {ticker}")


# ==========================================================
# MAIN
# ==========================================================

def main():
    for t in TICKERS:
        train_for_ticker(t)

    # monta DataFrame com todos os logs e salva em CSV
    if TRAINING_MONITOR_LOGS:
        df_logs = pd.DataFrame(TRAINING_MONITOR_LOGS)

        for col in ["time_s", "cpu_percent", "ram_percent", "ram_mb",
                    "gpu_util_percent", "gpu_mem_mb", "loss", "val_loss"]:
            if col in df_logs.columns:
                df_logs[col] = df_logs[col].astype(float).round(3)

        csv_path = MODEL_DIR / "training_monitor_logs.csv"
        df_logs.to_csv(csv_path, index=False)
        print("\n[MONITOR] CSV de monitoramento salvo em:")
        print(f"          {csv_path}")
    else:
        print("\n[MONITOR] Nenhum log gerado (sem treino?)")


if __name__ == "__main__":
    main()
