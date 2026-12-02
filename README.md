# SpamDetector_CNN.ipynb
Trabalho Faculdade Uninassau

# Detector de Spam em Mensagens com Redes Neurais

Protótipo desenvolvido para a disciplina de **Redes Neurais Artificiais** com o objetivo de classificar mensagens de texto entre **Normal** e **Spam** utilizando técnicas de Processamento de Linguagem Natural (PLN).

## Integrantes
- **Gustavo Felipe Silva**
- **Allysandrus Barbosa**
- **Leandro Costa**
- **Arlley Alisson**
- **Nathan Pereira**

## Descrição do Problema
Mensagens indesejadas (spam, phishing e golpes) geram sobrecarga para usuários e sistemas de comunicação. O sistema desenvolvido recebe uma mensagem de texto como entrada e retorna a classificação binária indicando se o conteúdo é **Normal** ou **Spam**, acompanhada da probabilidade estimada pelo modelo.

## Conjunto de Dados
- **Nome:** SMS Spam Collection
- **Origem:** UCI Machine Learning Repository
- **Volume:** 5.572 mensagens brutas (5.169 mensagens únicas após remoção de duplicatas)
- **Formato:** Arquivo tabular separado por tabulação (`label` e `text`)
- **Distribuição das Classes:** 87,37% Normal (`ham`) e 12,63% Spam (`spam`)

## Ferramentas e Tecnologias
- **Linguagem:** Python 3
- **Ambiente de Execução:** Google Colab
- **Deep Learning:** TensorFlow / Keras (`Embedding`, `GlobalAveragePooling1D`, `Dense`, `Dropout`)
- **Baseline e Métricas:** Scikit-Learn (`TfidfVectorizer`, `LogisticRegression`, `classification_report`, `confusion_matrix`)
- **Manipulação e Visualização:** Pandas, NumPy, Matplotlib, Seaborn

## Etapas do Fluxo do Projeto
1. **Limpeza e Normalização:** Conversão para minúsculas, substituição de URLs por `url` e números por `num`, remoção de pontuação e eliminação de duplicatas/nulos.
2. **Prevenção de Vazamento de Dados (Data Leakage):** Divisão estratificada em **Treino (70%)**, **Validação (15%)** e **Teste (15%)** realizada antes do ajuste do vetorizador TF-IDF e do Tokenizer.
3. **Baseline:** Treinamento de uma Regressão Logística com TF-IDF como referência estatística.
4. **Representação e Arquitetura:** Tokenização (vocabulário de 5.000 palavras), *padding* (tamanho fixo de 50 tokens) e rede neural composta por `Embedding (32D)` $\rightarrow$ `GlobalAveragePooling1D` $\rightarrow$ `Dense (16, ReLU)` $\rightarrow$ `Dropout (0.3)` $\rightarrow$ `Dense (1, Sigmoide)`.
5. **Treinamento:** Otimizador `Adam`, função de perda `Binary Cross-Entropy`, lotes de tamanho 32 e parada antecipada (`EarlyStopping`) monitorando a perda de validação.
6. **Avaliação:** Comparação entre Baseline e Rede Neural utilizando F1-Score, Precisão, Recall, Acurácia e Matriz de Confusão, além da análise de acertos, erros e limitações.

## Resultados Obtidos
| Modelo | Acurácia | F1-Score (Spam) |
| :--- | :---: | :---: |
| **Baseline (Regressão Logística + TF-IDF)** | ~96.9% | ~0.87 |
| **Rede Neural (Embeddings + Dense)** | ~98.1% | ~0.92 |

*(Nota: Substitua os valores aproximados acima pelos números exatos impressos nas Células 3 e 6 do seu notebook).*

## Como Executar o Projeto
1. Acesse o notebook `SpamDetector_CNN.ipynb` neste repositório ou abra-o diretamente no [Google Colab](https://colab.research.google.com/).
2. No menu superior do Colab, clique em **Ambiente de execução > Executar tudo**.
3. Aguarde o download automático da base de dados, o treinamento dos modelos e a geração dos gráficos.
4. Para testar novas mensagens manualmente, vá até a última célula e execute a função:
   ```python
   testar_mensagem("Digite aqui a mensagem que deseja testar")
