# Bio-Orbit Labs — IA Generativa para Engenharia (GAIE)
### Triagem preditiva de bioreatores de cristalização por dados de sensores

Global Solution 2026 · Indústria Espacial · Engenharia de Software 4º ano — FIAP

**Integrantes:** Sofia Coutinho – RM552534 · Anna Yagyu – RM550360 · Felipe Capriotti - RM98460 · Gustavo Kawamura - RM99679 · Gabriel Pacheco - RM550191

---

## 1. Problema e conexão espacial
Monitorar cristalização de proteína em órbita por imagem consome banda de telemetria cara.
Prevendo o **desfecho a partir dos sensores** (poucos bytes), antecipamos falhas e intervimos sem
depender da imagem. **ODS:** 9 (Inovação) e 3 (Saúde e bem-estar).

## 2. Dados (fonte)
Dataset **sintético** gerado por código (regra da disciplina permite IA generativa / dados sintéticos):
1500 linhas × 14 colunas, com relações de domínio entre condições (temperatura, pH, proteína,
precipitante, radiação cósmica, microvibração, manobra orbital, incubação) e o desfecho. ~12% de
ruído de rotulagem reflete a concordância humana imperfeita (~70%, como no MARCO). Os 4 rótulos de
desfecho — `Clear`, `Crystals`, `Other`, `Precipitate` — são os **mesmos** da entrega de Visão
Computacional, garantindo a integração entre as duas modalidades (sensores + imagem).

## 3. Metodologia (pipeline completo)
- **Pré-processamento + engenharia de atributos:** desvios do ótimo (`temp_dev`, `ph_dev`),
  padronização para modelos lineares, split estratificado 80/20.
- **Técnica 1 — Classificação** do desfecho: Regressão Logística × Random Forest (`class_weight='balanced'`).
- **Técnica 2 — Regressão** do tempo até maturação: Ridge × Random Forest Regressor.
- **Interpretabilidade — SHAP** (TreeExplainer) sobre a regressão: quantifica o impacto de cada
  variável; radiação cósmica e vibração ficam entre os maiores fatores.
- **Deploy:** app Gradio (condições → desfecho previsto + tempo estimado).

## 4. Resultados
Comparação por acurácia/F1 (classificação) e RMSE/MAE/R² (regressão); o melhor modelo de cada tarefa
é escolhido automaticamente. A engenharia de atributos costuma fazer a Ridge competir de igual com a
floresta na regressão.

## 5. Como executar
1. Abra `GenAI_GS.ipynb` no Google Colab (GPU não necessária).
2. `Executar tudo`. O dataset é gerado no próprio notebook (`bioreactor_runs.csv`).
3. Modelos salvos em `bio_orbit_gaie_classifier.joblib` e `bio_orbit_gaie_regressor.joblib`.
4. A última célula sobe o app Gradio e imprime a URL pública.

Localmente: `pip install -r requirements.txt`.

## 6. Estrutura
```
gaie/
├── GenAI_GS.ipynb
├── bioreactor_runs.csv                  # dataset gerado
├── bio_orbit_gaie_classifier.joblib
├── bio_orbit_gaie_regressor.joblib
├── requirements.txt
└── README.md
```

## Integração com Visão Computacional
Gen AI = lado **preventivo** (prevê o desfecho pelas condições, antes da imagem).
Computer Vision = lado **confirmatório** (confirma pela foto do cristal). Mesmos 4 rótulos do MARCO, duas
modalidades, um sistema de triagem do bioreator orbital.

## Links
- 🌐 App (Gradio): _(colar URL)_

## Limitações e trabalhos futuros
O dataset é sintético, gerado por regras de domínio; um próximo passo seria validar os modelos com
telemetria real de bioreatores. A clusterização apresentou silhueta baixa (~0,12), indicando que as
condições não formam grupos naturais bem separados — o que reforça o valor da abordagem
supervisionada. Melhorias futuras: ajuste de hiperparâmetros (GridSearch), gradient boosting
(XGBoost/LightGBM) e modelagem temporal da maturação.
