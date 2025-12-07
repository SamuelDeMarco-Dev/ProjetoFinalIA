#!/usr/bin/env python3
# train_fakebr_nb.py
"""
Pipeline simples para detecção de fake news (Português) usando TF-IDF + MultinomialNB.
Fonte do dataset: Fake.Br Corpus (GitHub: roneysco/Fake.br-Corpus).
"""

import os
import re
import sys
import unicodedata
import argparse
import joblib
import zipfile
from io import BytesIO
from pathlib import Path
from collections import Counter

import requests
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# NLTK for Portuguese stemming and stopwords
import nltk
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer

# ----------------------------
# Utilities: download / load
# ----------------------------
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/roneysco/Fake.br-Corpus/master"

def download_preprocessed_csv(dest_path="preprocessed.csv"):
    url = f"{GITHUB_RAW_BASE}/preprocessed/preprocessed.csv"
    print(f" tentando baixar CSV pré-processado de: {url}")
    r = requests.get(url, timeout=30)
    if r.status_code == 200 and len(r.content) > 0:
        with open(dest_path, "wb") as f:
            f.write(r.content)
        print(" CSV pré-processado salvo em", dest_path)
        return dest_path
    else:
        print(" CSV pré-processado não disponível (status_code=", r.status_code, ")")
        return None

def fetch_and_build_from_fulltexts(tmp_dir="fakebr_fulltexts"):
    """
    Tenta baixar arquivos de full_texts via zip do GitHub (repo completo),
    extrai e monta DataFrame com colunas ['title', 'text', 'label'].
    """
    zip_url = "https://github.com/roneysco/Fake.br-Corpus/archive/refs/heads/master.zip"
    print(" baixando repositório (zip)... isso pode demorar")
    r = requests.get(zip_url, timeout=60)
    r.raise_for_status()
    z = zipfile.ZipFile(BytesIO(r.content))
    z.extractall(tmp_dir)
    # localizar a pasta extraída
    base = Path(tmp_dir) / "Fake.br-Corpus-master" / "full_texts"
    fake_dir = base / "fake"
    true_dir = base / "true"
    rows = []
    for p in fake_dir.glob("*.txt"):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            # a estrutura geralmente tem título na primeira linha e resto no corpo; se não, usa todo o arquivo.
            lines = [l.strip() for l in txt.splitlines() if l.strip()]
            title = lines[0] if lines else ""
            body = "\n".join(lines[1:]) if len(lines) > 1 else txt
            rows.append({"title": title, "text": body, "label": "fake"})
        except Exception as e:
            print(" erro lendo", p, e)
    for p in true_dir.glob("*.txt"):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            lines = [l.strip() for l in txt.splitlines() if l.strip()]
            title = lines[0] if lines else ""
            body = "\n".join(lines[1:]) if len(lines) > 1 else txt
            rows.append({"title": title, "text": body, "label": "true"})
        except Exception as e:
            print(" erro lendo", p, e)
    df = pd.DataFrame(rows)
    return df

# ----------------------------
# Text preprocessing (Portuguese)
# ----------------------------
def normalize_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    # remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # normalize unicode (remove acentos)
    text = unicodedata.normalize("NFKD", text)
    text = "".join([c for c in text if not unicodedata.combining(c)])
    # remove urls
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # remove emails
    text = re.sub(r"\S+@\S+", " ", text)
    # keep letters and numbers and spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # collapse spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_and_stem(text, stop_words_set, stemmer):
    text = normalize_text(text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words_set and len(t) > 1]
    stems = [stemmer.stem(t) for t in tokens]
    return " ".join(stems)

# ----------------------------
# Main pipeline
# ----------------------------
def main(args):
    # --- prepare nltk resources ---
    nltk_data_needed = ["stopwords", "rslp"]
    for res in nltk_data_needed:
        try:
            nltk.data.find(f"corpora/{res}")
        except LookupError:
            print(f" baixando NLTK resource: {res} (necessário apenas na primeira execução)")
            nltk.download(res)

    stop_words = set(stopwords.words("portuguese"))
    stemmer = RSLPStemmer()

    # --- load dataset ---
    df = None
    if args.csv and Path(args.csv).exists():
        print(" carregando CSV local:", args.csv)
        df = pd.read_csv(args.csv)
    else:
        # tenta baixar preprocessed csv
        csv_path = download_preprocessed_csv(dest_path="preprocessed.csv")
        if csv_path and Path(csv_path).exists():
            df = pd.read_csv(csv_path)
            # tentar inferir colunas: se "label" e "text" já existem. se preprocessed do repo, pode ter 'label' e 'preprocessed_text'
            if "preprocessed_text" in df.columns and "label" in df.columns:
                df = df.rename(columns={"preprocessed_text": "text"})[["text", "label"]]
            elif "text" in df.columns and "label" in df.columns:
                df = df[["text", "label"]]
            else:
                print(" CSV pré-processado encontrado mas formato inesperado. Tentando construir do full_texts...")
                df = None
        if df is None:
            # baixar repo e construir
            df = fetch_and_build_from_fulltexts(tmp_dir="fakebr_tmp")
    print(" Dataset carregado. amostra:", df.shape)
    # Se houver títulos e corpos, cria uma coluna combinada
    if "title" in df.columns and "text" in df.columns:
        df["combined"] = df["title"].fillna("") + " " + df["text"].fillna("")
    elif "text" in df.columns:
        df["combined"] = df["text"].fillna("")
    else:
        raise RuntimeError("dataset não contém coluna de texto esperada ('text' ou 'combined').")

    # dropna e reset
    df = df.dropna(subset=["combined", "label"]).reset_index(drop=True)

    # --- preprocess texts ---
    print(" pré-processando textos (normalização + stopwords + stemming)...")
    df["proc_text"] = df["combined"].map(lambda t: tokenize_and_stem(t, stop_words, stemmer))

    # quick class balance check
    print(" distribuição de classes:", Counter(df["label"]))

    # --- split ---
    X = df["proc_text"].values
    y = df["label"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=args.test_size, random_state=42, stratify=y_enc)

    # --- vectorize ---
    print(" vetorizando com TF-IDF (max_features=%s)..." % args.max_features)
    tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=args.max_features)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # --- train Multinomial Naive Bayes ---
    print(" treinando MultinomialNB (alpha=%s)..." % args.alpha)
    nb = MultinomialNB(alpha=args.alpha)
    nb.fit(X_train_vec, y_train)

    # --- evaluation ---
    print(" avaliando no conjunto de teste...")
    y_pred = nb.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(" Accuracy:", acc)
    print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=le.classes_))
    print(" Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    # cross-validation (opcional)
    print(" cross-validation 5-fold (accuracy)...")
    cv_scores = cross_val_score(nb, tfidf.transform(X), y_enc, cv=5, scoring="accuracy")
    print(" CV accuracy (5-fold): mean=%.4f std=%.4f" % (cv_scores.mean(), cv_scores.std()))

    # --- salvar artefatos ---
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf, out_dir / "tfidf.pkl")
    joblib.dump(nb, out_dir / "nb_model.pkl")
    joblib.dump(le, out_dir / "label_encoder.pkl")
    print(" Modelos salvos em:", out_dir)

    # salvar um CSV com previsões para análise manual
    sample_df = pd.DataFrame({
        "text": X_test,
        "true_label": le.inverse_transform(y_test),
        "pred_label": le.inverse_transform(y_pred)
    })
    sample_df.to_csv(out_dir / "test_predictions_sample.csv", index=False)
    print(" Salvo arquivo de previsões:", out_dir / "test_predictions_sample.csv")

# Executar diretamente no Google Colab
class Args:
    csv = None
    test_size = 0.2
    max_features = 20000
    alpha = 1.0
    output_dir = "model_artifacts"

args = Args()
main(args)
