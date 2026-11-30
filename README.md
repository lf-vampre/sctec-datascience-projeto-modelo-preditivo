# Detecção de Ocupação: Predição para Eficiência Energética

Pipeline de Machine Learning (com KNN e Árvore de Decisão) ponta a ponta que prevê, a partir de sensores ambientais IoT, se um ambiente está **ocupado** ou **vazio**, para automatizar o desligamento inteligente de HVAC e iluminação em complexos industriais e tecnológicos (Indústria 4.0).

## Sumário

- [Problema](#problema)
- [Dados](#dados)
- [Pipeline](#pipeline)
- [Fase 1: Análise Exploratória (EDA)](#fase-1-análise-exploratória-eda)
- [Fase 2: Limpeza e Tratamento de Dados](#fase-2-limpeza-e-tratamento-de-dados)
- [Fase 3: Feature Engineering](#fase-3-feature-engineering)
- [Fase 4: Divisão dos Dados](#fase-4-divisão-e-balanceamento-dos-dados)
- [Fase 5: Escalonamento](#fase-5-escalonamento-de-variáveis)
- [Fase 6: Ajuste de Parâmetros e Overfitting](#fase-6-ajuste-de-parâmetros-e-combate-ao-overfitting)
- [Fase 7: Avaliação e Veredito](#fase-7-avaliação-e-veredito-final)
- [Tecnologias](#tecnologias)
- [Como executar](#como-executar)
- [Limitações e melhorias futuras](#limitações-e-melhorias-futuras)

## Problema

Salas técnicas e escritórios operacionais mantêm ar-condicionado e iluminação ligados mesmo sem ocupação, gerando custo energético desnecessário. O projeto resolve um problema de **classificação binária**:

- `Occupancy = 1`: ambiente ocupado
- `Occupancy = 0`: ambiente desocupado

Dois modelos são comparados: **KNN** (com escalonamento) e **Árvore de Decisão** (sem escalonamento).

## Dados

**Occupancy Detection Dataset** (UCI Machine Learning Repository / Kaggle), com os três arquivos originais (treino e dois de teste) unificados em `data/occupancy_completo.csv` (20.560 linhas e 7 colunas).

| Variável | Descrição |
|---|---|
| `date` | Timestamp da leitura (descartada na modelagem) |
| `Temperature` | Temperatura do ambiente (°C) |
| `Humidity` | Umidade relativa do ar (%) |
| `Light` | Luminosidade (Lux) |
| `CO2` | Concentração de CO2 (ppm) |
| `HumidityRatio` | Razão de umidade, derivada de umidade e temperatura |
| `Occupancy` | Variável alvo (0 = desocupado, 1 = ocupado) |

## Pipeline

```mermaid
flowchart LR
    A[1. EDA] --> B[2. Limpeza]
    B --> C[3. Feature Engineering]
    C --> D[4. Divisão treino/teste]
    D --> E[5. Escalonamento]
    E --> F[6. Ajuste de hiperparâmetros]
    F --> G[7. Avaliação e veredito]
```

---

## Fase 1: Análise Exploratória (EDA)

Nesta etapa, o dataset foi carregado e suas dimensões, tipos e estatísticas descritivas foram inspecionados. O formato da coluna `date` também foi avaliado. Em seguida, foram plotadas a distribuição das variáveis, a proporção das classes de `Occupancy` e a correlação de Pearson, para direcionar a estratégia de modelagem.

**Sobre a coluna `date`:** é um timestamp (série temporal de sensores). Como o objetivo é prever ocupação **somente a partir das leituras ambientais**, ela foi **descartada antes da modelagem numérica**. Mantê-la não traria informação útil para KNN/Árvore e poderia induzir o modelo a decorar horários.

### Distribuição da variável alvo

![grafico1](./images/grafico1.png)

### Distribuição das variáveis preditoras

![grafico2](./images/grafico2.png)

### Correlação de Pearson

![grafico3](./images/grafico3.png)

### Análise dos achados

**Estrutura:** 20.560 linhas e 7 colunas (`date`, 4 sensores, uma coluna calculada `HumidityRatio` e `Occupancy`).

**Desbalanceamento:** a classe *Desocupado* é maioria (~77%) e *Ocupado* ~23% (antes da limpeza). Não é extremo, mas justifica o uso de `stratify=y` na divisão e a análise de outras métricas além da acurácia.

**Padrões identificados:**
- `Light` é o preditor mais forte: ambientes ocupados têm luminosidade muito maior (luz acesa), e a correlação com `Occupancy` é a mais alta do conjunto (0,914).
- `Temperature` ficou com a segunda maior correlação (0,555).
- `CO2` também se destaca: a respiração humana eleva a concentração, com correlação é moderada e positiva (0,501).
- `Humidity` e `HumidityRatio` têm correlação fraca com o alvo e são fortemente correlacionadas entre si (redundância).
- `Light` e `CO2` têm distribuição assimétrica à direita, com cauda longa.

**Impacto na modelagem:**
- As escalas são muito diferentes (Lux > 1000 vs. Temperatura ~19-24), logo o **KNN exige `StandardScaler`**, enquanto a **Árvore de Decisão** dispensa escalonamento.
- A assimetria de `Light` e `CO2` sugere **mediana** na imputação (Fase 2) e atenção a outliers.
- Novas features combinando `CO2` e `Light` (Fase 3) tendem a ser promissoras.

---

## Fase 2: Limpeza e Tratamento de Dados

A coluna `date` foi descartada e as linhas duplicadas foram removidas, gerando o `df_tratado`, que preserva o `df` original sem modificações. Foi verificada a existência de dados ausentes e, como a base original não possui NaN, foram **simulados nulos em uma cópia** (`df_sim`) apenas para validar o pipeline de imputação. Por fim, foram utilizados boxplots para identificar outliers.

**Duplicatas e `date`:** a coluna `date` foi removida antes da checagem de duplicatas, pois com o timestamp nenhuma linha seria idêntica. Sem ele, as duplicatas representam leituras ambientais repetidas, que não trazem informação nova e podem **inflar a acurácia** ao cair simultaneamente em treino e teste.

**Por que mediana?** `Light` e `CO2` apresentam assimetria positiva (cauda longa à direita), e a média fica **acima** da mediana, puxada pelos valores altos. A mediana é robusta a esses extremos e representa melhor o valor típico. A imputação foi aplicada somente em `df_sim`, para validar o procedimento. Como a base real não possui nulos, o pipeline segue com o **`df_tratado`**, sem dados simulados.

> Em um cenário real com NaN, a mediana deveria ser calculada **apenas no conjunto de treino**, evitando Data Leakage.

### Boxplots de outliers

![grafico4](./images/grafico4.png)

### Resumo e achados

- **Outliers (critério IQR):** `CO2` concentra a maioria (1297), seguida de `Temperature` (398). `Light` tem poucos (8), porém os mais distantes da distribuição, como mostram os boxplots. `Humidity` e `HumidityRatio` não possuem outliers.
- **Decisão:** os outliers **não foram removidos**. Em `CO2` e `Light`, correspondem a salas cheias e luz acesa, ou seja, carregam o sinal de ocupação. Em `Temperature`, os desvios são pequenos em relação aos limites. A Árvore de Decisão é robusta a eles, e o `StandardScaler` os mantém como valores altos no KNN.

---

## Fase 3: Feature Engineering

Foi criada uma nova variável numérica a partir de operação matemática entre colunas existentes do `df_tratado`, com verificação prévia de valores nulos:

```python
razao_co2_luz = CO2 / (Light + 1)
```

**Justificativa:**
- **Ambiente vazio:** `Light` próximo de 0, portanto a razão tende ao próprio valor de `CO2` (em torno de 500).
- **Ambiente ocupado:** `Light` elevado (luz acesa) domina o denominador, e a razão fica próxima de 0.
- O `+1` no denominador evita **divisão por zero** quando `Light = 0`.

**Achados:**
- Não foram gerados valores nulos ou infinitos.
- Correlação com `Occupancy`: **-0,579**, superior em módulo à de `CO2` (0,495) e inferior à de `Light` (0,913).
- **Ressalva:** por ser derivada de `Light`, a feature é parcialmente redundante com ele e tende a agregar pouco ao desempenho. Foi mantida por atender ao requisito e por separar bem as classes.
- `FEATURES_MODELO` passa a conter 6 variáveis preditoras.

---

## Fase 4: Divisão e Balanceamento dos Dados

As variáveis preditoras (`X`) foram separadas da variável alvo (`y = Occupancy`) e os dados foram divididos em **80% treino e 20% teste**, com `stratify=y` e `random_state=42`. A divisão ocorre **antes** de qualquer transformação de escala.

**Por que dividir antes de escalar?** Transformações como o `StandardScaler` aprendem estatísticas (média e desvio padrão) a partir dos dados. Se calculadas sobre o conjunto completo, informações do teste "vazam" para o treino, e a acurácia fica **otimista e irreal** (Data Leakage). Com a divisão feita antes, o scaler aprende apenas com o treino e só aplica a transformação ao teste, simulando o cenário real.

**Por que `stratify=y` e `random_state=42`?**
- `stratify=y`: mantém a mesma proporção de classes em treino e teste, importante pelo desbalanceamento observado.
- `random_state=42`: garante reprodutibilidade.

**Balanceamento:** como o desbalanceamento é moderado, não foi aplicada reamostragem. A estratificação preserva a proporção original das classes.

---

## Fase 5: Escalonamento de Variáveis

O `StandardScaler` foi aplicado às variáveis destinadas ao KNN, com `fit_transform()` apenas no treino e `transform()` no teste. Os dados da Árvore de Decisão foram mantidos sem escalonamento.

**Por que o KNN precisa de escalonamento e a Árvore não?**
- **KNN:** classifica com base na **distância** entre pontos. Sem escalonamento, variáveis com valores grandes dominam o cálculo: `Light` (0 a >1000 Lux) e `razao_co2_luz` (até ~2000) pesariam muito mais que `Temperature` (19 a 24 °C) ou `HumidityRatio` (~0,003 a 0,006), mesmo sem serem necessariamente mais relevantes.
- **Árvore de Decisão:** em cada nó, testa **limiares** de uma variável por vez (ex.: `Light > 365`). Esses cortes dependem apenas da **ordem** dos valores, preservada por transformações lineares. Por isso, a árvore é **imune às diferenças de escala**.

**Verificação:** no treino, média ≈ 0 e desvio padrão ≈ 1. No teste, os valores ficam próximos, mas não exatos, o que é esperado, pois as estatísticas vêm do treino.

---

## Fase 6: Ajuste de Parâmetros e Combate ao Overfitting

Os hiperparâmetros dos dois modelos foram variados e a acurácia foi registrada em treino e teste: `n_neighbors` (K) no KNN e `max_depth` na Árvore de Decisão. A comparação entre as duas acurácias permite identificar overfitting e a configuração mais estável.

### Resultados do KNN

| K | Acurácia treino | Acurácia teste | Diferença |
|---|---|---|---|
| 1 | 1,0000 | 0,9950 | 0,0050 |
| 3 | 0,9959 | 0,9945 | 0,0014 |
| 5 | 0,9946 | 0,9948 | -0,0002 |
| 7 | 0,9935 | 0,9942 | -0,0008 |
| 11 | 0,9918 | 0,9916 | 0,0001 |
| 15 | 0,9907 | 0,9906 | 0,0001 |

### Resultados da Árvore de Decisão

| `max_depth` | Acurácia treino | Acurácia teste | Diferença |
|---|---|---|---|
| 1 | 0,9886 | 0,9882 | 0,0004 |
| 3 | 0,9892 | 0,9885 | 0,0007 |
| 5 | 0,9903 | 0,9885 | 0,0018 |
| 10 | 0,9963 | 0,9916 | 0,0046 |
| None | 1,0000 | 0,9916 | 0,0084 |

### Treino vs. teste

![grafico5](./images/grafico5.png)

### Análise de overfitting

**KNN:**
- **K = 1:** treino de 100% (cada ponto encontra a si mesmo como vizinho mais próximo, o que caracteriza memorização) e teste de 99,50%. Maior sinal de overfitting do KNN, embora a queda seja pequena.
- **K = 3:** diferença de 0,0014, com overfitting residual.
- **K = 5 e 7:** diferença treino-teste foi praticamente nula (-0,0002 e -0,0008), com teste de 99,48% e 99,42%. São as configurações mais estáveis.
- **K = 11 e 15:** diferença próxima de zero, porém com queda gradual da acurácia (99,16% e 99,06%), indício de leve **underfitting**.

**Árvore de Decisão:**
- **`max_depth=None`:** treino de 100% e teste de 99,16%, a maior diferença (0,0084). Overfitting claro: a árvore cresce até memorizar o treino.
- **`max_depth=10`:** mesmo desempenho no teste que `None` (99,16%), com diferença menor (0,0046). Overfitting moderado.
- **`max_depth=5`:** treino de 99,03% e teste de 98,85% (diferença de 0,0018).
- **`max_depth=1` e `3`:** diferenças mínimas (0,0004 e 0,0007), porém com acurácia ligeiramente inferior. Que uma árvore com um único corte já atinja 98,8% confirma o forte poder preditivo de `Light`.

### Configuração mais estável e configuração escolhida

- **KNN:** K = 5 reúne as duas qualidades: acurácia de teste de 99,48% e diferença treino-teste próxima de zero.
- **Árvore (mais estável):** `max_depth=1` e `3` têm as menores diferenças, porém com a menor acurácia de teste.
- **Árvore (escolhida):** `max_depth=10` alcança a maior acurácia de teste (99,16%) com overfitting moderado, menor que o de `None`. Foi adotada como o melhor compromisso entre acurácia e estabilidade.



---

## Fase 7: Avaliação e Veredito Final

Os modelos selecionados (KNN com K = 5 e Árvore com `max_depth=10`) foram treinados e avaliados exclusivamente sobre os dados de teste (3.824 amostras).

### Matrizes de confusão

![grafico6](./images/grafico6.png)

### Importância das variáveis (Árvore de Decisão)

![grafico7](./images/grafico7.png)

### Resultados

| Modelo | Acurácia | Falsos positivos | Falsos negativos | F1 (Ocupado) |
|---|---|---|---|---|
| **KNN (K = 5)** | **99,48%** | 13 | 7 | 0,9895 |
| Árvore de Decisão (`max_depth=10`) | 99,16% | 24 | 8 | 0,9833 |

- Para a automação predial, o **falso negativo** (sala ocupada classificada como vazia) é o erro mais crítico, pois o HVAC e a iluminação seriam desligados com pessoas presentes. O falso positivo apenas mantém o sistema ligado, gerando desperdício.
- O KNN obteve recall de 99,26% e precisão de 98,64% na classe *Ocupado*, contra 99,16% e 97,51% da Árvore. A Árvore perde principalmente em precisão, por gerar mais falsos positivos.
- A importância das variáveis da Árvore confirma o domínio de `Light`, coerente com a correlação de 0,913 da Fase 1.

### Veredito

O modelo adotado pelo sistema de automação predial é o **KNN (K = 5)**, por apresentar a maior acurácia no teste (99,48%), o menor número de falsos positivos (13 contra 24) e de falsos negativos (7 contra 8), além de melhor F1 na classe *Ocupado*.

**Considerações adicionais:**
- **KNN:** exige escalonamento e armazena todo o conjunto de treino, com custo de predição crescente. Isso é uma desvantagem para inferência em tempo real com muitos sensores.
- **Árvore:** dispensa escalonamento, tem predição muito rápida e é **interpretável** (regras do tipo `Light > limiar`), sendo uma alternativa viável para dispositivos de borda, com perda de apenas 0,32 ponto percentual de acurácia.
- **Ressalva:** a diferença entre os modelos é pequena, e ambos têm acurácia muito alta, o que indica um problema de separação simples, dominado por `Light`. Como os dados formam uma série temporal e a divisão foi aleatória, leituras vizinhas no tempo podem aparecer em treino e teste, o que tende a **otimizar** a acurácia.

---

## Tecnologias Utilizadas

- Python 3.12
- pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- Jupyter Notebook
- Ambiente virtual .venv

## Estrutura do repositório

```text
.
├── data/
│   └── occupancy_completo.csv
├── images/
│   └── grafico1.png ... grafico7.png
├── notebook/
│   └── pipeline_occupancy.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

## Como executar

1. Clonar o repositório:
   ```bash
   git clone https://github.com/lf-vampre/sctec-datascience-projeto-modelo-preditivo
   cd sctec-datascience-projeto-modelo-preditivo
   ```

2. Criar e ativar o ambiente virtual (Python 3.12):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. Instalar as dependências:
   ```bash
   pip install -r requirements.txt
   ```

4. Abrir o notebook (com jupyter ou vscode) e executar todas as células, em ordem:
   ```bash
   jupyter notebook notebook/pipeline_occupancy.ipynb
   ```

O notebook utiliza caminhos relativos (`../data/occupancy_completo.csv`) e semente fixa (`random_state=42`), garantindo reprodutibilidade.

## Limitações e melhorias futuras

- **Validação temporal:** os dados são uma série temporal e a divisão foi aleatória, o que pode otimizar a acurácia. Recomenda-se validar com divisão cronológica (`TimeSeriesSplit`).
- **Validação cruzada e busca de hiperparâmetros:** aplicar `GridSearchCV` em vez de um único conjunto de teste.
- **Features temporais:** testar hora do dia, dia da semana e médias móveis dos sensores.
- **Outros modelos:** comparar com Random Forest, Gradient Boosting e Regressão Logística.
- **Priorizar falsos negativos:** ajustar o limiar de decisão para reduzir o erro mais crítico.
- **Implantação:** empacotar o modelo (`joblib`) e expor por API para inferência em tempo real.
- **Generalização:** validar em ambientes distintos dos da coleta.

## Fluxo de versionamento

Branch `main` com o código final, branch `develop` para integração e *feature branches* (`feat/`, `fix/`, `chore/`) por tarefa, integradas com `merge --no-ff`.