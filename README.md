📘 README — Classificador de Fake News (Português) usando TF-IDF + Naive Bayes

Este projeto implementa um pipeline simples e eficiente para detecção de Fake News em língua portuguesa, utilizando:

TF-IDF para vetorização do texto

Naive Bayes Multinomial como classificador

Dataset Fake.Br Corpus, criado por Roney S. Coimbra

O código baixa automaticamente o dataset original do repositório oficial do Fake.Br Corpus no GitHub, realiza pré-processamento, treina o modelo e salva todos os artefatos necessários para uso posterior.

🧠 Principais Funcionalidades

✔ Download automático do dataset Fake.Br Corpus
✔ Construção do dataset a partir dos arquivos full_texts (fake/true)
✔ Pré-processamento completo (normalização, remoção de stopwords e stemming em português)
✔ Vetorização com TF-IDF bigramado (1,2)
✔ Treinamento do classificador Multinomial Naive Bayes
✔ Validação com train/test split e cross-validation
✔ Geração de relatórios de desempenho (accuracy, classification report, confusion matrix)
✔ Salvamento de artefatos (modelo, TF-IDF, label encoder e amostras de predição)

📂 Estrutura do Projeto
train_fakebr_nb.py        # Arquivo principal do pipeline
model_artifacts/          # Pasta criada automaticamente contendo:
 ├── tfidf.pkl            # Vetorizador TF-IDF treinado
 ├── nb_model.pkl         # Modelo Naive Bayes treinado
 ├── label_encoder.pkl     # Codificador de rótulos
 └── test_predictions_sample.csv  # Previsões do teste

📥 Dataset Utilizado

Fake.Br Corpus (Roneysco / Fake.br-Corpus)
Repositório:
https://github.com/roneysco/Fake.br-Corpus

O script realiza duas tentativas de carregamento:

Baixar o preprocessed.csv do repositório

Caso indisponível, baixa o ZIP completo do repositório e monta o dataset lendo:

full_texts/fake/*.txt

full_texts/true/*.txt

🔧 Tecnologias Utilizadas

Python 3

Scikit-learn

Pandas / NumPy

NLTK (stopwords + RSLPStemmer)

Joblib

Requests

🧹 Pré-processamento do Texto

O pipeline aplica:

Lowercase

Remoção de HTML

Normalização Unicode (remoção de acentos)

Remoção de URLs e e-mails

Remoção de caracteres especiais

Tokenização

Remoção de stopwords do português

Stemming com RSLPStemmer

▶️ Como Executar no Google Colab

Instale dependências:

!pip install requests joblib nltk scikit-learn


Baixe os recursos do NLTK:

import nltk
nltk.download("stopwords")
nltk.download("rslp")


Copie todo o conteúdo do script train_fakebr_nb.py.

Execute a célula.
Não é necessário passar argumentos: o script já cria a classe Args com os valores padrão.

⚙️ Opções do Script (quando usado fora do Colab)
python train_fakebr_nb.py \
    --csv caminho_para_um_csv_local.csv \
    --test_size 0.2 \
    --max_features 20000 \
    --alpha 1.0 \
    --output_dir model_artifacts


Todos os parâmetros são opcionais.

📊 Saída do Treinamento

O script exibe:

Accuracy

Classification Report

Confusion Matrix

Resultados de Cross-Validation (5-fold)

E salva os seguintes arquivos:

tfidf.pkl

nb_model.pkl

label_encoder.pkl

test_predictions_sample.csv

🏁 Como Usar o Modelo Treinado

Exemplo:

import joblib

tfidf = joblib.load("model_artifacts/tfidf.pkl")
model = joblib.load("model_artifacts/nb_model.pkl")
le = joblib.load("model_artifacts/label_encoder.pkl")

texto = "Notícia para testar o modelo"
proc = tokenize_and_stem(texto, stop_words, stemmer)
vec = tfidf.transform([proc])
pred = model.predict(vec)

print("Classe:", le.inverse_transform(pred)[0])

📜 Licença

O dataset Fake.Br Corpus é de autoria de Roney S. Coimbra e possui sua própria licença no repositório original.

O código deste projeto é livre para uso acadêmico e educacional.

👨‍💻 Autor

Adaptado e estruturado para uso em ensino, pesquisa e demonstrações de NLP aplicadas ao português.

Deseja alguma dessas opções?
