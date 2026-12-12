# 📱 Análise Preditiva e Classificação de Planos Telecom — Megaline

> **Result:** Random Forest recommends the right telecom plan with 80.87% accuracy, 11.51 percentage points above the 69.36% dummy baseline.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

---

## 👨‍💻 Apresentação & Prólogo

* **Autor:** Derik Petiz
* **Contexto:** Projeto Prático do Módulo de Introdução ao Aprendizado de Máquina — MBA em Data Science & Artificial Intelligence (TripleTen)
* **Objetivo:** Construir e comparar modelos de aprendizado de máquina supervisionado para classificar o comportamento de consumo de clientes de telecomunicações e recomendar a migração para planos de telefonia mais adequados.
* **Repositório Principal:** [GitHub](https://github.com/derikpetiz/Analise_de_Planos_Megaline)

---

## 📌 Descrição do Problema de Negócio

A operadora de telefonia celular **Megaline** identificou um desafio comercial relevante: um volume expressivo de sua base de clientes ainda utiliza planos legados (antigos). Para otimizar a receita e melhorar a retenção, a empresa deseja migrar estrategicamente esses usuários para seus dois novos planos principais: **Smart** e **Ultra**.

### 🎯 Objetivo do Modelo
Desenvolver um modelo preditivo de classificação supervisionada capaz de analisar o comportamento de uso mensal dos clientes (quantidade de chamadas, minutos falados, mensagens de texto enviadas e consumo de internet em MB) e recomendar o plano ideal (**Smart** = `0` ou **Ultra** = `1`).

### 📐 Critério de Aceite (Métrica de Sucesso)
* **Métrica Principal:** Acurácia (*Accuracy*).
* **Meta do Projeto:** Alcançar uma acurácia mínima de **0.75 (75%)** no conjunto de teste não observado.

---

## 📊 Estrutura e Distribuição dos Dados

O conjunto de dados (`users_behavior.csv`) contém **3.214 registros** e **5 colunas**, sem valores ausentes ou duplicados.

| Variável | Tipo | Descrição |
| :--- | :---: | :--- |
| `calls` | `float64` | Número de chamadas telefônicas realizadas no mês |
| `minutes` | `float64` | Duração total das chamadas (em minutos) |
| `messages` | `float64` | Quantidade de mensagens de texto enviadas |
| `mb_used` | `float64` | Tráfego de dados de internet consumido (em MB) |
| `is_ultra` | `int64` | **Variável Alvo:** `1` se o cliente usa o plano Ultra, `0` se usa o plano Smart |

![Distribuição da Variável Alvo](class_distribution.png)

> **Distribuição da Base:** Cerca de **69.35%** dos usuários pertencem ao plano Smart (classe 0) e **30.65%** ao plano Ultra (classe 1), configurando um desequilíbrio de classes moderado.

---

## ⚙️ Metodologia e Arquitetura da Solução

1. **Análise Exploratória & Balanceamento:** Verificação da integridade dos dados e identificação do desbalanceamento de classes.
2. **Divisão Estruturada dos Dados (60/20/20):** Separação em **Treino (60%)**, **Validação (20%)** e **Teste (20%)**.
3. **Teste de Sanidade (*Dummy Classifier*):** Avaliação de um modelo de referência cego que prediz sempre a classe majoritária (Smart).
4. **Treinamento e Otimização de Hiperparâmetros:** Busca exaustiva em grade para 3 algoritmos de classificação:
   * Árvore de Decisão (*Decision Tree*)
   * Floresta Aleatória (*Random Forest*)
   * Regressão Logística (*Logistic Regression*)
5. **Validação Final Cega:** Avaliação dos modelos otimizados no conjunto de Teste.

---

## 📈 Resultados e Discussão

### 1. Desempenho Comparativo dos Modelos

![Comparação de Desempenho dos Modelos](model_comparison.png)

| Modelo | Acurácia Treino | Acurácia Validação | Acurácia Teste Final | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Dummy Classifier (Baseline)** | — | 0.6936 | **0.6936** | ❌ Abaixo da meta |
| Árvore de Decisão (`max_depth=7`) | 0.8333 | 0.7944 | **0.7944** | ✅ Acima da meta |
| **Floresta Aleatória (`n_estimators=50`)** | **0.8760** | **0.8087** | **0.8087** | **🏆 Campeão** |
| Regressão Logística | 0.7413 | 0.7220 | **0.7220** | ❌ Abaixo da meta |

### 2. Principais Achados Técnicos e de Negócio

* **Superação do Baseline:** O modelo campeão (**Random Forest**) alcançou **80.87% de acurácia** no teste final, superando o modelo *dummy* (69.36%) em **+11.51 pontos percentuais** e a meta estipulada (75%) em **+5.87 pontos percentuais**.
* **Controle de Overfitting:** A Árvore de Decisão pura mostrou sinais de memorização quando sem limite de profundidade; a Floresta Aleatória, ao agregar múltiplas árvores, apresentou um desempenho mais estável e generalizável neste experimento.
* **Limitação da Regressão Logística:** Com acurácia de 72.20% (abaixo da meta), o modelo linear não conseguiu capturar de forma satisfatória as fronteiras não lineares de consumo entre os planos.

---

## 🔍 Importância das Variáveis (*Feature Importance*)

![Importância das Variáveis](feature_importance.png)

A análise de importância de atributos do modelo campeão revelou que o **tráfego de dados de internet (`mb_used`)** é a variável mais discriminativa na decisão entre os planos Smart e Ultra, seguida pela **duração das chamadas (`minutes`)**. Variáveis como quantidade de chamadas (`calls`) e mensagens (`messages`) exercem menor peso relativo na recomendação.

---

## 🚀 How to run / Como Executar

1. Clone o repositório:
   ```bash
   git clone https://github.com/derikpetiz/Analise_de_Planos_Megaline.git
   cd Analise_de_Planos_Megaline
   ```
2. Instale as dependências (Python 3.12 recomendado):
   ```bash
   pip install -r requirements.txt
   ```
3. Abra e execute o notebook:
   ```bash
   jupyter notebook notebook.ipynb
   ```

---

## ⚠️ Limitations / Limitações

- A acurácia é a única métrica reportada: com classes desbalanceadas (69,35% Smart), precisão, recall e F1 por classe dariam uma visão mais completa dos erros de recomendação.
- O modelo usa apenas quatro variáveis de uso mensal; preço, tempo de casa, reclamações e perfil do cliente não entram na recomendação e podem mudar a decisão comercial.
- Os resultados vêm de uma única divisão treino/validação/teste (60/20/20) desta base; outra amostra ou outro período pode produzir acurácia diferente.
- Recomendar o plano "certo" pelo uso passado não garante satisfação nem receita: clientes podem mudar de comportamento após a migração, e isso não foi avaliado.

---

## 👤 Autor

**Derik Petiz** — Cientista de Dados & IA

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Derik_Petiz-blue.svg)](https://www.linkedin.com/in/derikpetiz)
[![GitHub](https://img.shields.io/badge/GitHub-derikpetiz-black.svg)](https://github.com/derikpetiz)


---

## 🔁 Reprodutibilidade, seed e leitura da tabela de resultados

- **Seed verificada no notebook:** `SEED = 12345`, usada como `random_state=SEED` nas divisões treino/validação/teste e nos modelos que aceitam esse parâmetro. Com as versões fixadas em `requirements.txt`, a execução deve reproduzir as divisões e os resultados reportados.
- **Validação × teste na tabela:** todos os modelos aparecem com o mesmo valor em validação e em teste (o campeão, Random Forest, com **0.8087** nas duas colunas). No notebook, validação e teste são conjuntos **distintos** (divisões separadas de 20% cada, com a seed acima) — a igualdade em 4 casas exibida na tabela não deve ser lida como se o mesmo conjunto tivesse sido reusado — e também não é, por si só, evidência de dois resultados independentes idênticos. Para auditar os valores sem arredondamento, reexecute o notebook e compare as saídas de validação e de teste.
- **Testes automatizados:** `pytest` valida o schema de `users_behavior.csv` (colunas, 3.214 linhas documentadas, valores completos e `is_ultra` ∈ {0, 1}); o CI roda a suíte a cada push/PR.
