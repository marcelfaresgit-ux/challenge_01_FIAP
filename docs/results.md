# Resultados dos modelos

## Comparação de desempenho

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Business Cost |
|--------|----------|-----------|--------|----|---------|--------|---------------|
| DummyClassifier | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 | 1870.0 |
| Regressão Logística | 0.7317 | 0.4967 | 0.7995 | 0.6127 | 0.8347 | 0.6256 | 678.0 |
| MLP (PyTorch) | 0.7977 | 0.6369 | 0.5535 | 0.5923 | 0.8415 | 0.6400 | 953.0 |

## Análise dos resultados

O DummyClassifier foi usado como baseline mínimo para verificar se os modelos treinados realmente agregavam valor. Como esperado, ele teve desempenho fraco, especialmente em precision, recall e F1-score.

A Regressão Logística apresentou o melhor equilíbrio entre desempenho técnico e critério de negócio. Mesmo sem a maior accuracy, ela alcançou o melhor recall, o melhor F1-score e o menor custo de negócio, o que indica maior capacidade de identificar clientes com risco real de churn sem deixar tantos casos importantes passarem despercebidos.

A MLP implementada em PyTorch funcionou corretamente e apresentou a melhor accuracy, além de superar ligeiramente a Regressão Logística em ROC-AUC e PR-AUC. Isso mostra que a rede neural conseguiu boa capacidade de separação global entre as classes. Ainda assim, ficou abaixo da Regressão Logística em recall, F1-score e custo de negócio, indicando que perdeu mais clientes com churn real do que o baseline linear.

## Trade-off de negócio

No contexto de churn, um falso negativo costuma ser mais caro do que um falso positivo. Isso acontece porque, ao não identificar um cliente que realmente vai cancelar, a empresa perde a oportunidade de agir preventivamente e reter receita.

Por esse motivo, o projeto considerou uma métrica de custo em que falsos negativos recebem penalização maior. Nesse critério, a Regressão Logística apresentou o melhor resultado, com custo de negócio menor do que a MLP e muito inferior ao baseline DummyClassifier.

## Conclusão

Considerando as métricas técnicas e a visão de negócio, a Regressão Logística seria o modelo recomendado para esta versão da entrega, principalmente por priorizar melhor o recall e reduzir mais o custo associado ao churn não identificado. A MLP continua sendo uma alternativa válida para futuras iterações, especialmente com ajuste de hiperparâmetros, threshold de classificação e engenharia adicional de features.
