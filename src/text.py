
"""Ticket text preprocessing, classification and evaluation."""

from pathlib import Path
import re
import json
import random

import joblib
import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    f1_score,
)

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

for folder in (PROCESSED, MODELS, DOCS):
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# NLTK resources
for resource, package in [
    ("corpora/stopwords", "stopwords"),
    ("tokenizers/punkt", "punkt"),
]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(package, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def clean_text(text):
    """Remove URLs, references, punctuation and digits; normalize case."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"\bord\d+\b", " ", text)
    text = re.sub(r"\bt\d+\b", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text):
    """Tokenize cleaned text into whitespace-separated words."""
    return clean_text(text).split()


def preprocess_text(text):
    """Remove English stopwords and apply Porter stemming."""
    tokens = tokenize_text(text)
    return " ".join(
        STEMMER.stem(token)
        for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    )


class TicketMLP(nn.Module):
    """Feed-forward classifier for sentence embeddings."""

    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def evaluate_classifier(y_true, y_pred, labels):
    """Return common classification evaluation metrics."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
    }


def write_text_report(report):
    """Save the ticket classification experiment report."""
    lines = [
        "# Ticket Text Classification Report",
        "",
        "## Dataset",
        f"- Total tickets: {report['total_tickets']}",
        f"- Categories: {report['categories']}",
        f"- Training samples: {report['train_size']}",
        f"- Testing samples: {report['test_size']}",
        "",
        "## Text preprocessing",
        "- Lowercase conversion.",
        "- URLs, mentions, hashtags and order references removed.",
        "- Punctuation and numeric characters removed.",
        "- English stopwords removed for the classical pipeline.",
        "- Porter stemming used for the classical pipeline.",
        "- MiniLM receives lightly cleaned text without stemming.",
        "",
        "## Bag of Words and TF-IDF",
        f"- BoW vocabulary size: {report['bow_vocabulary_size']}",
        f"- BoW matrix shape: {report['bow_shape']}",
        f"- TF-IDF vocabulary size: {report['tfidf_vocabulary_size']}",
        f"- TF-IDF matrix shape: {report['tfidf_shape']}",
        f"- TF-IDF sparsity: {report['tfidf_sparsity']:.4f}",
        "",
        "## TF-IDF + Logistic Regression",
        f"- Accuracy: {report['tfidf_accuracy']:.4f}",
        f"- Macro-F1: {report['tfidf_macro_f1']:.4f}",
        "",
        "### Per-class metrics",
    ]

    for label, metrics in report["tfidf_per_class"].items():
        lines.append(
            f"- {label}: precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}"
        )

    lines.extend([
        "",
        "### Confusion matrix",
        "```text",
        str(report["tfidf_confusion_matrix"]),
        "```",
        "",
        "## MiniLM + PyTorch MLP",
        f"- Embedding model: {EMBEDDING_MODEL_NAME}",
        f"- Embedding dimension: {EMBEDDING_DIM}",
        f"- Accuracy: {report['mlp_accuracy']:.4f}",
        f"- Macro-F1: {report['mlp_macro_f1']:.4f}",
        "",
        "### Per-class metrics",
    ])

    for label, metrics in report["mlp_per_class"].items():
        lines.append(
            f"- {label}: precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}"
        )

    lines.extend([
        "",
        "### Confusion matrix",
        "```text",
        str(report["mlp_confusion_matrix"]),
        "```",
        "",
        "## Model comparison",
        f"- TF-IDF Logistic Regression macro-F1: {report['tfidf_macro_f1']:.4f}",
        f"- MiniLM MLP macro-F1: {report['mlp_macro_f1']:.4f}",
        f"- Selected routing model: {report['selected_model']}",
        "",
        "## Training configuration",
        "- Stratified 80/20 train/test split.",
        "- Random state: 42.",
        "- MLP: 100 epochs, Adam optimizer, cross-entropy loss.",
        "- Dropout regularization.",
        "",
                "## Preprocessing examples",
    ])

    for i, example in enumerate(report["preprocessing_examples"], start=1):
        lines.extend([
            f"### Example {i}",
            f"- Original: {example['original']}",
            f"- Cleaned: {example['cleaned']}",
            f"- After stopword removal and stemming: {example['processed']}",
            "",
        ])

    lines.extend([
        "## Manual TF-IDF calculation",
        "- Term frequency (TF) = number of times a term occurs in a document / total terms in that document.",
        "- Smoothed inverse document frequency (IDF) = log((1 + N) / (1 + df)) + 1.",
        "- TF-IDF = TF × IDF, followed by L2 normalization in scikit-learn.",
        "",
        "### Worked example",
        "- Corpus: Document 1 = 'late delivery late'; Document 2 = 'refund pending'.",
        "- N = 2 documents; the term 'late' appears twice in Document 1, which has 3 terms.",
        "- TF('late') = 2 / 3 = 0.6667.",
        "- Document frequency df('late') = 1.",
        "- IDF('late') = log((1 + 2) / (1 + 1)) + 1 = log(1.5) + 1 = 1.4055.",
        "- Unnormalized TF-IDF = 0.6667 × 1.4055 = approximately 0.9370.",
        "- The final value is adjusted by L2 normalization across the document's feature vector.",
        "",
        "## Five most informative TF-IDF terms",
    ])

    for term, score in report["top_tfidf_terms"]:
        lines.append(f"- {term}: maximum absolute class coefficient = {score:.4f}")

    lines.extend([
        "",
        "## Stemming versus lemmatization",
        "1. Stemming removes word endings using rules and may produce non-dictionary roots; lemmatization returns a valid dictionary lemma.",
        "2. Stemming is generally faster and simpler; lemmatization uses vocabulary and linguistic analysis and is usually more computationally expensive.",
        "3. For example, stemming 'studies' may produce 'studi', while lemmatization produces 'study'.",
        "",
        "## Misclassified examples",
    ])

    for item in report["errors"]:
        lines.append(
            f"- Model: {item['model']}; Actual: {item['actual']}; "
            f"Predicted: {item['predicted']}; Text: {item['text']}"
        )

    (DOCS / "text_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_text_classification():
    """Run preprocessing, both classifiers, evaluation and persistence."""
    df = pd.read_csv(RAW / "tickets.csv")
    df = df.dropna(subset=["ticket_text", "category"]).copy()

    df["clean_text"] = df["ticket_text"].apply(clean_text)
    df["processed_text"] = df["ticket_text"].apply(preprocess_text)

    # Save cleaned tickets for inspection.
    df.to_csv(PROCESSED / "tickets_clean.csv", index=False)

    # Five preprocessing examples.
    examples = []
    for _, row in df.head(5).iterrows():
        examples.append({
            "original": row["ticket_text"],
            "cleaned": row["clean_text"],
            "processed": row["processed_text"],
        })

    # Bag of Words analysis.
    bow = CountVectorizer()
    bow_matrix = bow.fit_transform(df["processed_text"])

    # TF-IDF analysis.
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df["processed_text"])

    tfidf_sparsity = (
        1.0 - tfidf_matrix.nnz /
        (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])
    )

    # Stratified split: same indices used for both classifiers.
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=df["category"],
        random_state=SEED,
    )

    X_train_text = df.iloc[train_idx]["processed_text"].tolist()
    X_test_text = df.iloc[test_idx]["processed_text"].tolist()
    y_train = df.iloc[train_idx]["category"].to_numpy()
    y_test = df.iloc[test_idx]["category"].to_numpy()

    labels = sorted(df["category"].unique())

    # TF-IDF Logistic Regression: fit vectorizer only on training text.
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    logreg = LogisticRegression(
        max_iter=2000,
        C=5.0,
        class_weight="balanced",
        random_state=SEED,
    )
    logreg.fit(X_train_tfidf, y_train)
    tfidf_predictions = logreg.predict(X_test_tfidf)

    tfidf_metrics = evaluate_classifier(
        y_test, tfidf_predictions, labels
    )

    joblib.dump(
        {"vectorizer": vectorizer, "classifier": logreg, "labels": labels},
        MODELS / "ticket_tfidf_v1.pkl",
    )

    # MiniLM semantic embeddings. No stemming or stopword removal.
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    lightly_cleaned = df["clean_text"].tolist()

    embeddings = embedding_model.encode(
        lightly_cleaned,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    if embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM}-dimensional embeddings, "
            f"received {embeddings.shape[1]}"
        )

    X_train_emb = torch.tensor(
        embeddings[train_idx], dtype=torch.float32
    )
    X_test_emb = torch.tensor(
        embeddings[test_idx], dtype=torch.float32
    )

    label_to_id = {label: i for i, label in enumerate(labels)}
    y_train_ids = torch.tensor(
        [label_to_id[x] for x in y_train], dtype=torch.long
    )
    y_test_ids = torch.tensor(
        [label_to_id[x] for x in y_test], dtype=torch.long
    )

    mlp = TicketMLP(EMBEDDING_DIM, len(labels))
    optimizer = torch.optim.Adam(
        mlp.parameters(), lr=0.001, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()

    epochs = 100
    batch_size = 32
    loss_history = []

    mlp.train()
    for epoch in range(epochs):
        permutation = torch.randperm(X_train_emb.size(0))
        epoch_loss = 0.0

        for start in range(0, len(permutation), batch_size):
            batch_indices = permutation[start:start + batch_size]
            batch_x = X_train_emb[batch_indices]
            batch_y = y_train_ids[batch_indices]

            optimizer.zero_grad()
            logits = mlp(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(batch_indices)

        average_loss = epoch_loss / len(permutation)
        loss_history.append(average_loss)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1:03d}/{epochs} "
                f"Loss: {average_loss:.4f}"
            )

    mlp.eval()
    with torch.no_grad():
        logits = mlp(X_test_emb)
        mlp_predictions_ids = torch.argmax(logits, dim=1).numpy()

    id_to_label = {i: label for label, i in label_to_id.items()}
    mlp_predictions = np.array([
        id_to_label[i] for i in mlp_predictions_ids
    ])

    mlp_metrics = evaluate_classifier(
        y_test, mlp_predictions, labels
    )

    torch.save({
        "state_dict": mlp.state_dict(),
        "input_dim": EMBEDDING_DIM,
        "num_classes": len(labels),
        "labels": labels,
        "label_to_id": label_to_id,
    }, MODELS / "ticket_mlp_v1.pt")

    # Save embedding vectors and training history.
    np.save(PROCESSED / "ticket_embeddings.npy", embeddings)
    pd.DataFrame({
        "epoch": range(1, epochs + 1),
        "loss": loss_history
    }).to_csv(PROCESSED / "mlp_training_loss.csv", index=False)

   
    # Collect genuine errors from both classifiers.
    errors = []

    for model_name, predictions in [
        ("TF-IDF Logistic Regression", tfidf_predictions),
        ("MiniLM + PyTorch MLP", mlp_predictions),
    ]:
        for idx, actual, predicted in zip(test_idx, y_test, predictions):
            if actual != predicted:
                errors.append({
                    "model": model_name,
                    "actual": actual,
                    "predicted": predicted,
                    "text": df.iloc[idx]["ticket_text"],
                })

    errors = errors[:5]

    # Find five terms with the strongest class coefficients.
    feature_names = vectorizer.get_feature_names_out()
    max_coefficients = np.max(np.abs(logreg.coef_), axis=0)
    top_indices = np.argsort(max_coefficients)[-5:][::-1]

    top_tfidf_terms = [
        (str(feature_names[i]), float(max_coefficients[i]))
        for i in top_indices
    ]

    report = {
        "total_tickets": len(df),
        "categories": labels,
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "bow_vocabulary_size": len(bow.vocabulary_),
        "bow_shape": list(bow_matrix.shape),
        "tfidf_vocabulary_size": len(tfidf.vocabulary_),
        "tfidf_shape": list(tfidf_matrix.shape),
        "tfidf_sparsity": tfidf_sparsity,
        "tfidf_accuracy": tfidf_metrics["accuracy"],
        "tfidf_macro_f1": tfidf_metrics["macro_f1"],
        "tfidf_per_class": tfidf_metrics["per_class"],
        "tfidf_confusion_matrix": tfidf_metrics["confusion_matrix"],
        "mlp_accuracy": mlp_metrics["accuracy"],
        "mlp_macro_f1": mlp_metrics["macro_f1"],
        "mlp_per_class": mlp_metrics["per_class"],
        "mlp_confusion_matrix": mlp_metrics["confusion_matrix"],
        "selected_model": (
            "TF-IDF Logistic Regression"
            if tfidf_metrics["macro_f1"] >= mlp_metrics["macro_f1"]
            else "MiniLM + PyTorch MLP"
        ),
        "preprocessing_examples": examples,
        "top_tfidf_terms": top_tfidf_terms,
        "errors": errors,
    }


    write_text_report(report)

    print("\nTF-IDF Logistic Regression")
    print(classification_report(y_test, tfidf_predictions, zero_division=0))
    print("Macro-F1:", tfidf_metrics["macro_f1"])

    print("\nMiniLM + PyTorch MLP")
    print(classification_report(y_test, mlp_predictions, zero_division=0))
    print("Macro-F1:", mlp_metrics["macro_f1"])

    print("\nEmbedding shape:", embeddings.shape)
    print("Selected routing model:", report["selected_model"])
    print("Saved docs/text_report.md")

    return report


def classify_ticket(text):
    """Classify one ticket using the selected saved TF-IDF model."""
    bundle = joblib.load(MODELS / "ticket_tfidf_v1.pkl")
    cleaned = preprocess_text(text)
    features = bundle["vectorizer"].transform([cleaned])

    probabilities = bundle["classifier"].predict_proba(features)[0]
    best_idx = int(np.argmax(probabilities))

    return (
        bundle["labels"][best_idx],
        float(probabilities[best_idx]),
    )


if __name__ == "__main__":
    run_text_classification()
