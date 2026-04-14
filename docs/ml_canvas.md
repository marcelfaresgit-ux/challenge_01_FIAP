# ML Canvas - Predição de Churn em Telecom

## 1. Problema de negócio

Uma operadora de telecom enfrenta perda recorrente de clientes e precisa identificar, com antecedência, quais usuários apresentam maior risco de cancelamento. O objetivo do projeto é apoiar a equipe de negócio na priorização de ações de retenção.

## 2. Objetivo da solução

Construir um modelo preditivo de churn capaz de classificar clientes com risco de cancelamento e disponibilizar essa previsão por meio de uma API reutilizável, com pipeline reproduzível e documentado.

## 3. Stakeholders

- Diretoria de negócio
- Time de CRM e retenção
- Time de dados e machine learning
- Time de engenharia e plataforma

## 4. Decisão que será apoiada

O modelo será usado para priorizar clientes com maior probabilidade de churn, permitindo:

- contato preventivo
- ofertas personalizadas
- campanhas de retenção segmentadas
- redução de perda de receita

## 5. Variável alvo

- `churn`
- Tipo: classificação binária
- Valores:
  - `1`: cliente com churn
  - `0`: cliente sem churn

## 6. Unidade de predição

Cada registro representa um cliente da operadora, com atributos de relacionamento, cobrança e serviços contratados.

## 7. Fontes de dados

- Dataset público Telco Customer Churn
- Variáveis tabulares com informações de contrato, cobrança e perfil de serviço

## 8. Features principais

- `tenure_months`
- `monthly_charges`
- `total_charges`
- `support_tickets`
- `avg_call_minutes`
- `contract_type`
- `internet_service`
- `payment_method`
- `paperless_billing`

## 9. Hipóteses de negócio

- Clientes com menor tempo de permanência tendem a apresentar churn maior.
- Contratos mensais apresentam maior risco de cancelamento.
- Alguns perfis de pagamento e serviço de internet concentram maior churn.
- Falsos negativos geram maior impacto financeiro do que falsos positivos.

## 10. Métricas técnicas

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

## 11. Métrica de negócio

- Custo ponderado de erro
- Falso negativo com penalização maior do que falso positivo

Justificativa:
Não identificar um cliente que realmente vai cancelar costuma ser mais caro para o negócio do que realizar uma ação de retenção desnecessária.

## 12. Baselines

- DummyClassifier
- Regressão Logística

## 13. Modelo principal

- Rede neural MLP em PyTorch

## 14. Restrições e requisitos

- Pipeline reproduzível
- Seeds fixas
- Validação estratificada
- Tracking de experimentos com MLflow
- API com FastAPI
- Testes automatizados
- Logging estruturado
- Documentação técnica e Model Card

## 15. Riscos

- Desbalanceamento da variável alvo
- Possível drift de comportamento dos clientes ao longo do tempo
- Features derivadas podem não refletir totalmente a operação real
- Threshold padrão pode não ser o ideal para o negócio

## 16. Limitações

- O dataset público pode não representar integralmente a realidade da operadora.
- Algumas variáveis operacionais reais não estão disponíveis.
- O modelo precisa de monitoramento contínuo para manter desempenho.

## 17. Plano de ação com a previsão

- Classificar clientes por risco de churn
- Priorizar os casos mais críticos para ação do time de retenção
- Monitorar desempenho do modelo e impacto nas métricas de negócio
- Reavaliar periodicamente threshold e estratégia de campanha

## 18. Critério inicial de sucesso

O projeto será considerado bem-sucedido se:

- superar o DummyClassifier com folga
- apresentar desempenho competitivo entre baseline linear e MLP
- reduzir custo de negócio associado a churn não identificado
- entregar uma solução reproduzível, testada e pronta para inferência via API
