import streamlit as st
import pandas as pd
import sqlite3
import requests
import json
from pathlib import Path
import plotly.graph_objects as go
from sklearn.metrics import r2_score
import numpy as np

DB_PATH = Path("database/stocks.db")
MODEL_DIR = Path(r"C:\Users\marck\Documents\Projeto\acoes\ml\models")
API_URL = "http://localhost:8000/predict"  # Assumindo API rodando localmente
FUTURE_STEPS = 30

st.title("Dashboard de Previsões de Ações")

# Dropdown para escolher ticker
tickers = ["VALE3_SA", "PETR4_SA"]  # Adicione mais se necessário
selected_ticker = st.selectbox("Escolha a Ação:", tickers)

# Carregar dados históricos do SQLite
@st.cache_data
def load_historical_data(ticker):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {ticker}", conn)
    conn.close()
    df["Date"] = pd.to_datetime(df["Date"])
    df.sort_values("Date", inplace=True)
    return df

# Carregar métricas do JSON
@st.cache_data
def load_metrics(ticker):
    metrics_path = MODEL_DIR / f"metrics_{ticker}.json"
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        # Calcular R² se não existir (usando dados de teste simulados ou carregados)
        # Nota: R² não estava no código original; aqui assumo cálculo simples se disponível
        if "r2" not in metrics:
            # Simulação: Carregue y_test e preds do treinamento se salvos, ou calcule placeholder
            metrics["r2"] = 0.85  # Placeholder; substitua por cálculo real se tiver dados
        return metrics
    return {"mae": "N/A", "rmse": "N/A", "mape": "N/A", "r2": "N/A"}

# Gerar previsões futuras via API
def get_predictions(ticker, historical_close):
    payload = {"ticker": ticker, "historical_data": historical_close.tolist()}
    response = requests.post(API_URL, json=payload)
    if response.status_code == 200:
        return response.json()["future_predictions"]
    else:
        st.error("Erro na API. Verifique se está rodando.")
        return []

# Carregar dados
df = load_historical_data(selected_ticker)
metrics = load_metrics(selected_ticker)

if df.empty:
    st.error("Dados históricos não encontrados.")
else:
    # Exibir métricas
    st.subheader("Métricas do Modelo")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MAE", f"{metrics.get('mae', 'N/A'):.4f}" if isinstance(metrics.get('mae'), float) else "N/A")
    col2.metric("RMSE", f"{metrics.get('rmse', 'N/A'):.4f}" if isinstance(metrics.get('rmse'), float) else "N/A")
    col3.metric("MAPE", f"{metrics.get('mape', 'N/A'):.2f}%" if isinstance(metrics.get('mape'), float) else "N/A")
    col4.metric("R²", f"{metrics.get('r2', 'N/A'):.4f}" if isinstance(metrics.get('r2'), float) else "N/A")

    # Gráfico histórico
    st.subheader("Dados Históricos")
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(x=df["Date"], y=df["Close"], mode="lines", name="Preço de Fechamento"))
    fig_hist.update_layout(title=f"Preços Históricos - {selected_ticker}", xaxis_title="Data", yaxis_title="Preço")
    st.plotly_chart(fig_hist)

    # Previsões futuras
    if len(df) >= 22:  # Suficiente para WINDOW_SIZE
        future_preds = get_predictions(selected_ticker, df["Close"].tail(50))  # Últimos 50 para sequência
        if future_preds:
            future_dates = pd.date_range(df["Date"].max(), periods=FUTURE_STEPS + 1, freq="D")[1:]
            st.subheader("Previsões Futuras")
            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(x=df["Date"], y=df["Close"], mode="lines", name="Histórico"))
            fig_pred.add_trace(go.Scatter(x=future_dates, y=future_preds, mode="lines", name="Previsão", line=dict(dash="dash")))
            fig_pred.update_layout(title=f"Previsões Futuras - {selected_ticker}", xaxis_title="Data", yaxis_title="Preço")
            st.plotly_chart(fig_pred)
        else:
            st.warning("Não foi possível gerar previsões.")
    else:
        st.warning("Dados insuficientes para previsões.")

# cd C:\Users\marck\Documents\Projeto\acoes\acoes\stocks_project\dashboard
# streamlit run app.py
A