# Financeiro-Rede-Neural-LSTM
Projeto LSTM Rede Neural

Documentação Técnica – Projeto de Previsão de Ações com LSTM 

Este documento apresenta a documentação técnica detalhada do projeto de previsão de preços de ações utilizando redes neurais LSTM. A documentação está organizada por script e inclui explicações das principais funções, decisões de arquitetura e aspectos relevantes para avaliação acadêmica. 

1. Script de Coleta de Dados (data_collection.py) 

Este script é responsável pela ingestão de dados históricos de mercado e pela persistência desses dados em um banco de dados SQLite. Ele garante padronização, consistência e atualização automática das informações. 

1.1 Função create_database() 

Cria a estrutura básica do banco de dados SQLite. Caso o diretório ou o arquivo do banco não existam, eles são criados automaticamente. Essa função garante que o pipeline não falhe por ausência de infraestrutura. 

1.2 Função fetch_stock_data() 

Responsável por realizar o download dos dados históricos utilizando a biblioteca yfinance. Os dados são coletados sempre entre uma data inicial fixa e a data atual, garantindo reprodutibilidade dos experimentos e atualização contínua do banco. 

1.3 Função clean_columns() 

Padroniza os dados retornados pelo yfinance, tratando problemas comuns como colunas multi-indexadas, nomes inconsistentes e ausência de variáveis essenciais. Essa etapa é fundamental para garantir que o modelo receba dados consistentes. 

1.4 Função save_raw_data() 

Persiste os dados tratados em tabelas individuais por ativo no SQLite. A separação por ativo facilita manutenção, auditoria e futuras expansões do projeto. 

2. Script de Treinamento do Modelo (train_models.py) 

Este script implementa todo o processo de treinamento, avaliação e salvamento dos modelos LSTM. Ele também inclui mecanismos de monitoramento computacional durante o treino. 

2.1 Função create_sequences() 

Transforma a série temporal em um conjunto de dados supervisionado por meio de janelas deslizantes. Cada amostra contém uma sequência de 60 dias de dados e o alvo corresponde ao preço de fechamento do dia seguinte. 

2.2 Função build_lstm_model() 

Define a arquitetura da rede neural LSTM. O modelo contém duas camadas LSTM empilhadas, Dropout para regularização e camadas densas para regressão. Essa arquitetura foi escolhida para capturar padrões temporais complexos sem sobreajuste excessivo. 

2.3 Callback TrainingMonitorCallback 

Callback personalizado que monitora tempo de execução por época, uso de CPU, RAM e GPU. Esses dados são registrados para análise posterior, permitindo avaliar o custo computacional do treinamento. 

2.4 Avaliação do Modelo 

Após o treinamento, o modelo é avaliado utilizando métricas estatísticas como MAE, RMSE, MAPE, R² e coeficiente de correlação de Pearson. O Pearson é utilizado para medir o alinhamento entre valores reais e previstos, com foco na tendência temporal. 

3. Script da API de Inferência (api.py) 

Este script disponibiliza o modelo treinado por meio de uma API REST construída com FastAPI, simulando um ambiente real de produção. 

3.1 Endpoint /predict 

Recebe dados históricos normalizados, prepara as sequências temporais e executa previsões futuras de forma iterativa para múltiplos passos à frente. 

3.2 Função predict_future() 

Realiza previsões passo a passo, realimentando a saída do modelo como entrada para o próximo passo. Essa estratégia permite prever horizontes futuros maiores, mesmo com modelos treinados para passo único. 

3.3 Middleware de Monitoramento 

Intercepta chamadas ao endpoint de inferência e registra métricas como tempo de resposta, uso de CPU e consumo de memória, armazenando os dados em CSV para análise posterior. 

4. Script do Dashboard (streamlit_app.py) 

Este script centraliza a visualização dos resultados do projeto em um dashboard interativo. 

4.1 Visualização de Métricas 

Exibe métricas estatísticas do modelo, incluindo MAE, RMSE, MAPE, R² e Pearson, permitindo avaliação quantitativa do desempenho. 

4.2 Backtest Temporal 

Apresenta a comparação entre valores reais e previstos ao longo do tempo, respeitando a ordem cronológica, o que evita vazamento de dados e reflete um cenário real de uso. 

4.3 Monitoramento Operacional 

Exibe dados de monitoramento do treinamento e da API, fornecendo uma visão operacional do sistema, além da performance estatística do modelo. 

5. Considerações Finais 

Este projeto demonstra uma aplicação completa de Machine Learning em séries temporais financeiras, abrangendo desde a ingestão e tratamento dos dados até a disponibilização do modelo em produção. A abordagem adotada prioriza organização, reprodutibilidade, avaliação estatística e monitoramento. 
