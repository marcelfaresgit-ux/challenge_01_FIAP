# Tech Challenge Fase 01

Projeto end-to-end para previsão de churn em telecom, com pipeline de dados, baselines em Scikit-Learn, MLP em PyTorch, rastreamento de experimentos com MLflow e API de inferência em FastAPI.

## Objetivo

O objetivo deste projeto é identificar clientes com maior risco de churn para apoiar ações de retenção em uma operadora de telecom. A entrega foi construída para cobrir o ciclo completo de uma solução de machine learning:

- entendimento do problema
- preparação dos dados
- comparação entre modelos
- rastreamento de experimentos
- disponibilização por API
- testes, documentação e monitoramento

## Stack utilizada

- Python 3.11+
- Pandas e NumPy
- Scikit-Learn
- PyTorch
- MLflow
- FastAPI
- Pytest
- Ruff

## Estrutura do projeto

```text
.
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- artifacts/
|-- docs/
|-- notebooks/
|-- src/churn_prediction/
`-- tests/
```

## Dataset

O projeto espera um arquivo CSV em `data/raw/telco_churn.csv`.

Ele aceita:

- o formato interno preparado neste repositório
- o dataset IBM Telco Customer Churn, com mapeamento automático das colunas mais comuns

Colunas esperadas no formato interno:

- `tenure_months`
- `monthly_charges`
- `total_charges`
- `support_tickets`
- `avg_call_minutes`
- `contract_type`
- `internet_service`
- `payment_method`
- `paperless_billing`
- `churn`

### Dataset real recomendado

Recomenda-se o uso do dataset IBM Telco Customer Churn, com 7.043 registros, bastante utilizado em problemas de classificação binária para churn.

Fontes:

- [IBM Docs - Telco Customer Churn](https://www.ibm.com/docs/en/cognos-analytics/11.2.x?topic=samples-telco-customer-churn)
- [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Para usar no projeto:

1. Baixe o CSV.
2. Renomeie o arquivo para `telco_churn.csv`.
3. Salve em `data/raw/`.

O código já tenta adaptar automaticamente colunas como:

- `tenure` ou `Tenure Months` para `tenure_months`
- `MonthlyCharges` para `monthly_charges`
- `TotalCharges` para `total_charges`
- `Contract` para `contract_type`
- `InternetService` para `internet_service`
- `PaymentMethod` para `payment_method`
- `PaperlessBilling` para `paperless_billing`
- `Churn` ou `Churn Value` para `churn`

## Configuração do ambiente

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

## Como executar

### 1. Rodar os testes

```bash
python -m pytest
```

### 2. Verificar lint e estilo

```bash
python -m ruff check .
python -m ruff format --check .
```

### 3. Treinar os modelos

```bash
python -m churn_prediction.models.train
```

### 4. Subir a API

```bash
python -m uvicorn churn_prediction.api.main:app --reload
```

Depois, acesse:

- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs`

## Modelos implementados

Os modelos avaliados neste projeto são:

- DummyClassifier
- Regressão Logística
- MLP em PyTorch

## Resultados principais

Com o dataset real, os resultados obtidos foram:

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Business Cost |
|--------|----------|-----------|--------|----|---------|--------|---------------|
| DummyClassifier | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 | 1870.0 |
| Regressão Logística | 0.7317 | 0.4967 | 0.7995 | 0.6127 | 0.8347 | 0.6256 | 678.0 |
| MLP (PyTorch) | 0.7977 | 0.6369 | 0.5535 | 0.5923 | 0.8415 | 0.6400 | 953.0 |

Leitura rápida dos resultados:

- o DummyClassifier serviu como baseline mínimo
- a Regressão Logística teve o melhor equilíbrio entre recall, F1-score e custo de negócio
- a MLP teve melhor accuracy, ROC-AUC e PR-AUC, mas ficou atrás da Regressão Logística no critério de negócio

## Artefatos gerados

Após o treinamento, os principais artefatos ficam em:

- `data/artifacts/metrics.json`
- `data/artifacts/models/preprocessing_pipeline.joblib`
- `data/artifacts/models/baseline_model.joblib`
- `data/artifacts/models/mlp_model.pt`
- `mlruns/`

## API

Endpoints disponíveis:

- `GET /health`
- `POST /predict`

Exemplo de payload:

```json
{
  "tenure_months": 24,
  "monthly_charges": 89.9,
  "total_charges": 1840.5,
  "support_tickets": 2,
  "avg_call_minutes": 120.0,
  "contract_type": "Month-to-month",
  "internet_service": "Fiber optic",
  "payment_method": "Electronic check",
  "paperless_billing": "Yes"
}
```

## Documentação complementar

Os materiais de apoio e entrega estão em:

- [`docs/architecture.md`](C:\Users\marce\Documents\estudos\docs\architecture.md)
- [`docs/ml_canvas.md`](C:\Users\marce\Documents\estudos\docs\ml_canvas.md)
- [`docs/model_card.md`](C:\Users\marce\Documents\estudos\docs\model_card.md)
- [`docs/monitoring.md`](C:\Users\marce\Documents\estudos\docs\monitoring.md)
- [`docs/results.md`](C:\Users\marce\Documents\estudos\docs\results.md)
- [`docs/video_star.md`](C:\Users\marce\Documents\estudos\docs\video_star.md)

## Entregáveis cobertos

- estrutura organizada com `src/`, `data/`, `tests/`, `notebooks/` e `docs/`
- `pyproject.toml` como fonte única de dependências e ferramentas
- baselines com DummyClassifier e Regressão Logística
- MLP em PyTorch com early stopping
- MLflow para tracking de parâmetros e métricas
- FastAPI com Pydantic, middleware de latência e logging estruturado
- testes automatizados
- notebook de EDA
- ML Canvas
- Model Card
- plano de monitoramento
- documentação de arquitetura
- resultados documentados
- roteiro STAR

## Resumo para apresentação

- Situation: churn alto e necessidade de priorizar retenção
- Task: construir pipeline reproduzível com baselines, MLP e API
- Action: EDA, pré-processamento, tracking no MLflow, comparação de modelos e empacotamento em FastAPI
- Result: solução modular, reproduzível, testada e pronta para evolução
