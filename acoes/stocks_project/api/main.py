import threading
import time
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from pathlib import Path
import streamlit as st
import requests
import json
import sqlite3
import plotly.graph_objects as go
import sys
from datetime import datetime
import psutil
import os
import csv

# Caminhos e configs
MODEL_DIR = Path(r"C:\Users\marck\Documents\Projeto\acoes\ml\models")
DB_PATH = Path(r"C:\Users\marck\Documents\Projeto\acoes\database\stocks.db")
WINDOW_SIZE = 60
FUTURE_STEPS = 30  # usado na API (30 dias)
API_HOST = "127.0.0.1"
API_PORT = 8000
API_LOG_PATH = MODEL_DIR / "api_monitor_logs.csv"

app = FastAPI(title="Stock Prediction API")

# Processo para medir CPU/RAM
PROCESS = psutil.Process(os.getpid())


class PredictionRequest(BaseModel):
    ticker: str
    historical_data: list[dict]


# ==========================
# FUNÇÕES AUXILIARES API
# ==========================

def load_model_and_scaler(ticker: str):
    model_path = MODEL_DIR / f"lstm_{ticker}.keras"
    scaler_path = MODEL_DIR / f"scaler_{ticker}.joblib"
    if not model_path.exists() or not scaler_path.exists():
        raise HTTPException(status_code=404, detail=f"Modelo ou scaler não encontrado para {ticker}")
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def prepare_sequences(data: np.ndarray, window: int):
    if len(data) < window:
        raise HTTPException(status_code=400, detail=f"Dados insuficientes. Precisa de pelo menos {window} pontos.")
    X = []
    for i in range(len(data) - window + 1):
        X.append(data[i:i+window])
    return np.array(X)


def predict_future(model, scaler, last_seq: np.ndarray, steps: int):
    """
    Faz previsão iterativa para 'steps' passos à frente,
    usando a mesma lógica do treinamento (Close na coluna 0).
    """
    preds = []
    cur = last_seq.copy()
    for _ in range(steps):
        p_scaled = model.predict(cur.reshape(1, WINDOW_SIZE, -1), verbose=0)[0][0]
        dummy = np.zeros((1, scaler.scale_.shape[0]))
        dummy[0, 0] = p_scaled
        p_real = scaler.inverse_transform(dummy)[0, 0]
        preds.append(p_real)
        cur = np.roll(cur, -1, axis=0)
        cur[-1, 0] = p_scaled
    return preds


def log_api_metrics(path: str, method: str, status_code: int, elapsed_s: float):
    """
    Salva uma linha de log de monitoramento da API em CSV.
    Só é chamado para o endpoint /predict (para não poluir com outras rotas).
    """
    try:
        cpu = psutil.cpu_percent(interval=0.0)
        mem_percent = PROCESS.memory_percent()
        mem_mb = PROCESS.memory_info().rss / (1024 * 1024)

        file_exists = API_LOG_PATH.exists()

        with open(API_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "timestamp",
                    "path",
                    "method",
                    "status_code",
                    "response_ms",
                    "cpu_percent",
                    "ram_percent",
                    "ram_mb",
                ])
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                path,
                method,
                status_code,
                round(elapsed_s * 1000, 3),  # em ms
                round(cpu, 2),
                round(mem_percent, 2),
                round(mem_mb, 2),
            ])
    except Exception:
        # Não quebra a API se der erro no log
        pass


# ==========================
# MIDDLEWARE DE MONITORAMENTO
# ==========================

@app.middleware("http")
async def api_monitor_middleware(request: Request, call_next):
    """
    Middleware que mede tempo de resposta e uso de CPU/RAM.
    Vamos logar apenas chamadas ao /predict, que é o endpoint do modelo.
    """
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start

    path = request.url.path
    method = request.method
    status_code = response.status_code

    # Loga somente o endpoint de inferência
    if path == "/predict":
        log_api_metrics(path, method, status_code, elapsed)

    return response


# ==========================
# ENDPOINTS API
# ==========================

@app.post("/predict")
def predict_stock(req: PredictionRequest):
    model, scaler = load_model_and_scaler(req.ticker)
    df = pd.DataFrame(req.historical_data)
    expected = ["Close", "Open", "High", "Low", "Volume"]
    for col in expected:
        if col not in df.columns:
            df[col] = df["Close"]
    df = df[expected]
    scaled = scaler.transform(df.values)
    seqs = prepare_sequences(scaled, WINDOW_SIZE)
    last_seq = seqs[-1]
    preds = predict_future(model, scaler, last_seq, FUTURE_STEPS)
    return {"ticker": req.ticker, "future_predictions": preds}


@app.get("/")
def root():
    return {"message": "API de previsão ativa"}


# ==========================
# STREAMLIT
# ==========================

def run_streamlit():
    st.set_page_config(page_title="FIAP - Previsão de Ações", layout="wide")

    st.title("📊 Previsão de Ações + Monitoramento")

    # Seletor central de ticker
    tickers = ["VALE3_SA", "PETR4_SA"]
    selected_ticker = st.selectbox("Escolha o ticker:", tickers)

    # --------- loaders ---------

    @st.cache_data
    def load_historical_data(ticker):
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql(f"SELECT * FROM {ticker}", conn)
        conn.close()
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values("Date", inplace=True)
        return df

    @st.cache_data
    def load_training_monitor_logs():
        csv_path = MODEL_DIR / "training_monitor_logs.csv"
        if csv_path.exists():
            return pd.read_csv(csv_path)
        return None

    @st.cache_data
    def load_metrics(ticker):
        path = MODEL_DIR / f"metrics_{ticker}.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    @st.cache_data
    def load_backtest(ticker):
        path = MODEL_DIR / f"backtest_{ticker}.csv"
        if path.exists():
            df = pd.read_csv(path)
            df["Date"] = pd.to_datetime(df["Date"])
            return df
        return None

    @st.cache_data
    def load_api_monitor_logs():
        if API_LOG_PATH.exists():
            df = pd.read_csv(API_LOG_PATH)
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            return df
        return None

    # 🔁 função para chamar a API /predict a partir do Streamlit
    def get_forecast_from_api(ticker: str, df_hist: pd.DataFrame, steps: int = 30):
        """
        Usa a API /predict para gerar previsões FUTURE_STEPS dias à frente.
        Mesmo que 'steps' não seja passado para a API, FUTURE_STEPS=30 no backend.
        """
        expected = ["Close", "Open", "High", "Low", "Volume"]
        for col in expected:
            if col not in df_hist.columns:
                df_hist[col] = df_hist["Close"]

        # Garante que tem pelo menos WINDOW_SIZE pontos
        if len(df_hist) < WINDOW_SIZE:
            st.warning(f"Histórico insuficiente para previsão ({len(df_hist)} registros). "
                       f"Necessário pelo menos {WINDOW_SIZE}.")
            return []

        data_list = df_hist[expected].to_dict("records")

        try:
            resp = requests.post(
                f"http://{API_HOST}:{API_PORT}/predict",
                json={"ticker": ticker, "historical_data": data_list},
                timeout=10,
            )
            if resp.status_code != 200:
                st.error(f"Erro na API: {resp.status_code} - {resp.text}")
                return []
            data = resp.json()
            return data.get("future_predictions", [])
        except Exception as e:
            st.error(f"Erro ao chamar a API /predict: {e}")
            return []

    # Carrega dados
    df_hist = load_historical_data(selected_ticker)
    metrics = load_metrics(selected_ticker)
    logs_train = load_training_monitor_logs()
    backtest_df = load_backtest(selected_ticker)
    logs_api = load_api_monitor_logs()

    # ==========================
    # MÉTRICAS DO MODELO (inclui Pearson)
    # ==========================

    st.markdown("### 📊 Métricas do Modelo (conjunto de teste)")

    if metrics:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("MAE", f"{metrics.get('mae', 0):.4f}")
        c2.metric("RMSE", f"{metrics.get('rmse', 0):.4f}")
        c3.metric("MAPE (%)", f"{metrics.get('mape', 0):.2f}%")
        c4.metric("R²", f"{metrics.get('r2', 0):.4f}")
        c5.metric("Pearson", f"{metrics.get('pearson', 0):.4f}")
    else:
        st.info("Ainda não há métricas para esse ticker. Rode o script de treinamento.")

    # ==========================
    # MONITORAMENTO DA API (AGORA REAL!)
    # ==========================

    st.markdown("### 🧩 Monitoramento da API (tempo de resposta e recursos)")

    if logs_api is None or logs_api.empty:
        st.info("Ainda não há logs de monitoramento da API. "
                "Altere o ticker ou recarregue a página para gerar previsões e popular os logs.")
    else:
        # Foca apenas no endpoint /predict
        df_api = logs_api[logs_api["path"] == "/predict"].copy()
        df_api.sort_values("timestamp", inplace=True)

        # Tabela com últimas 30 chamadas
        st.write("Últimas chamadas ao endpoint `/predict`:")
        cols_show = ["timestamp", "status_code", "response_ms", "cpu_percent", "ram_percent", "ram_mb"]
        cols_show = [c for c in cols_show if c in df_api.columns]

        st.dataframe(
            df_api.tail(30)[cols_show],
            use_container_width=True,
            hide_index=True,
        )

        # Métricas agregadas
        avg_resp = df_api["response_ms"].mean()
        max_resp = df_api["response_ms"].max()
        total_calls = len(df_api)

        c1, c2, c3 = st.columns(3)
        c1.metric("⏱️ Tempo médio de resposta", f"{avg_resp:.1f} ms")
        c2.metric("🐢 Tempo máx. de resposta", f"{max_resp:.1f} ms")
        c3.metric("📡 Total de chamadas", f"{total_calls}")

        # Gráfico de linha do tempo de resposta
        fig_api = go.Figure()
        fig_api.add_trace(go.Scatter(
            x=df_api["timestamp"],
            y=df_api["response_ms"],
            mode="lines+markers",
            name="Tempo de resposta (ms)"
        ))
        fig_api.update_layout(
            xaxis_title="Horário",
            yaxis_title="ms",
            legend_title="Métrica",
        )
        st.plotly_chart(fig_api, use_container_width=True)

    # ==========================
    # MONITORAMENTO DO TREINO
    # ==========================

    st.markdown("### 📋 Monitoramento do Treino (CPU / RAM / GPU por época)")

    if logs_train is None:
        st.warning("Nenhum dado de treino encontrado.")
    else:
        for col in ["time_s", "cpu_percent", "ram_percent", "ram_mb",
                    "gpu_util_percent", "gpu_mem_mb", "loss", "val_loss"]:
            if col in logs_train.columns:
                logs_train[col] = logs_train[col].astype(float).round(3)

        df_t = logs_train[logs_train["ticker"] == selected_ticker].copy()

        if df_t.empty:
            st.info("Ainda não há treino para essa ação.")
        else:
            df_t = df_t.rename(columns={
                "epoch": "Época",
                "time_s": "Tempo (s)",
                "cpu_percent": "CPU (%)",
                "ram_percent": "RAM (%)",
                "gpu_util_percent": "GPU (%)",
                "ram_mb": "RAM (MB)",
                "gpu_mem_mb": "GPU Mem (MB)",
                "loss": "Erro treino",
                "val_loss": "Erro validação",
            })

            cols_show_train = [
                "Época",
                "Tempo (s)",
                "CPU (%)",
                "RAM (%)",
                "GPU (%)",
                "Erro treino",
                "Erro validação",
            ]

            st.dataframe(
                df_t[cols_show_train],
                use_container_width=True,
                hide_index=True,
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("⏱️ Tempo médio por época", f"{df_t['Tempo (s)'].mean():.2f}s")
            c2.metric("💻 CPU média usada", f"{df_t['CPU (%)'].mean():.1f}%")
            c3.metric("🧠 RAM média usada", f"{df_t['RAM (%)'].mean():.1f}%")

    # ==========================
    # REAL x PREVISTO NO HISTÓRICO (BACKTEST)
    # ==========================

    st.markdown("### 📈 Backtest: Real x Previsto no tempo")

    if backtest_df is None or backtest_df.empty:
        st.warning("Backtest não encontrado para esse ticker. Rode o treinamento para gerar o arquivo backtest_.")
    else:
        # Gráfico de linha Real vs Previsto
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(
            x=backtest_df["Date"],
            y=backtest_df["Real"],
            mode="lines",
            name="Real"
        ))
        fig_ts.add_trace(go.Scatter(
            x=backtest_df["Date"],
            y=backtest_df["Predicted"],
            mode="lines",
            name="Previsto"
        ))
        fig_ts.update_layout(
            xaxis_title="Data",
            yaxis_title="Preço (R$)",
            legend_title="Série",
        )
        st.plotly_chart(fig_ts, use_container_width=True)

        # ==========================
        # SCATTER REAL x PREVISTO (PEARSON)
        # ==========================

        st.markdown("### 🔗 Correlação Real x Previsto (Pearson)")

        real_vals = backtest_df["Real"].values
        pred_vals = backtest_df["Predicted"].values

        if metrics and "pearson" in metrics:
            pearson_val = metrics["pearson"]
        else:
            pearson_val = float(np.corrcoef(real_vals, pred_vals)[0, 1])

        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=real_vals,
            y=pred_vals,
            mode="markers",
            name="Pontos (Real x Previsto)",
            opacity=0.7
        ))
        # reta y = x (previsão perfeita)
        min_val = min(real_vals.min(), pred_vals.min())
        max_val = max(real_vals.max(), pred_vals.max())
        fig_scatter.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="y = x (perfeito)",
            line=dict(dash="dash")
        ))
        fig_scatter.update_layout(
            title=f"Real x Previsto — Pearson = {pearson_val:.4f}",
            xaxis_title="Valor Real (R$)",
            yaxis_title="Valor Previsto (R$)",
            legend_title="Legenda",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # ==========================
    # PREVISÃO PARA OS PRÓXIMOS 30 DIAS (via API)
    # ==========================

    st.markdown("### 🔮 Previsão para os próximos 30 dias")

    if len(df_hist) < WINDOW_SIZE:
        st.warning(f"Não há dados suficientes para prever. "
                   f"São necessários pelo menos {WINDOW_SIZE} registros.")
    else:
        # últimos 120 dias reais para contexto
        hist_window = 120
        df_hist_plot = df_hist.tail(hist_window)

        future_preds = get_forecast_from_api(selected_ticker, df_hist)

        if not future_preds:
            st.warning("Não foi possível obter previsões da API.")
        else:
            forecast_days = len(future_preds)
            last_date = df_hist["Date"].max()
            future_dates = pd.date_range(last_date, periods=forecast_days + 1, freq="D")[1:]

            fig_forecast = go.Figure()
            fig_forecast.add_trace(go.Scatter(
                x=df_hist_plot["Date"],
                y=df_hist_plot["Close"],
                mode="lines",
                name="Histórico (Real)"
            ))
            fig_forecast.add_trace(go.Scatter(
                x=future_dates,
                y=future_preds,
                mode="lines+markers",
                name=f"Previsão ({forecast_days} dias)",
                line=dict(dash="dash")
            ))

            fig_forecast.update_layout(
                xaxis_title="Data",
                yaxis_title="Preço (R$)",
                legend_title="Série",
            )

            st.plotly_chart(fig_forecast, use_container_width=True)


# ==========================
# LAUNCHER
# ==========================

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "api":
        uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
    else:
        api_thread = threading.Thread(
            target=lambda: uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
        )
        api_thread.daemon = True
        api_thread.start()
        time.sleep(2)
        run_streamlit()

# streamlit run main.py    cd C:\Users\marck\Documents\Projeto\acoes\acoes\stocks_project\api
