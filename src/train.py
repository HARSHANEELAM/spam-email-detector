"""
Spam Email Detector — Model Training & Comparison
TF-IDF + Naive Bayes, SVM, Logistic Regression
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

from src.preprocess import load_data, add_features


def build_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )),
        ("clf", classifier),
    ])


def evaluate_model(pipeline, X_train, X_test, y_train, y_test, name):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = None
    if hasattr(pipeline.named_steps["clf"], "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    elif hasattr(pipeline.named_steps["clf"], "decision_function"):
        y_proba = pipeline.decision_function(X_test)

    acc  = accuracy_score(y_test, y_pred)
    roc  = roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0
    cv   = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")

    return {
        "Model"   : name,
        "Accuracy": round(acc, 4),
        "ROC_AUC" : round(roc, 4),
        "CV_Mean" : round(cv.mean(), 4),
        "CV_Std"  : round(cv.std(), 4),
        "y_pred"  : y_pred,
        "y_proba" : y_proba,
    }


def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=["Ham","Spam"],
                yticklabels=["Ham","Spam"])
    plt.title(f"Confusion Matrix — {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/confusion_matrix.png")


def plot_roc_curves(all_results, y_test):
    plt.figure(figsize=(10, 7))
    for r in all_results:
        if r["y_proba"] is not None:
            fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
            plt.plot(fpr, tpr, label=f"{r['Model']} (AUC={r['ROC_AUC']})")
    plt.plot([0,1],[0,1],"k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Spam Classifiers")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/roc_curves.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/roc_curves.png")


def plot_top_tfidf_features(pipeline, n=20):
    tfidf  = pipeline.named_steps["tfidf"]
    clf    = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return
    coef   = clf.coef_.flatten()
    terms  = tfidf.get_feature_names_out()
    top_spam = np.argsort(coef)[-n:]
    top_ham  = np.argsort(coef)[:n]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    axes[0].barh([terms[i] for i in top_spam], coef[top_spam], color="#e74c3c", alpha=0.8)
    axes[0].set_title("Top SPAM Indicator Words")
    axes[1].barh([terms[i] for i in top_ham],  coef[top_ham],  color="#2ecc71", alpha=0.8)
    axes[1].set_title("Top HAM Indicator Words")
    plt.tight_layout()
    plt.savefig("outputs/top_features.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/top_features.png")


def train():
    df = load_data()
    df = add_features(df)

    X = df["clean_text"]
    y = df["label_num"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Naive Bayes"         : build_pipeline(MultinomialNB()),
        "Complement NB"       : build_pipeline(ComplementNB()),
        "Logistic Regression" : build_pipeline(LogisticRegression(max_iter=1000, random_state=42)),
        "Linear SVM"          : build_pipeline(LinearSVC(random_state=42, max_iter=2000)),
        "Random Forest"       : build_pipeline(RandomForestClassifier(n_estimators=100, random_state=42)),
    }

    all_results, summary = [], []
    print("\n🚀 Training models...\n")
    for name, pipeline in models.items():
        print(f"  Training {name}...")
        result = evaluate_model(pipeline, X_train, X_test, y_train, y_test, name)
        all_results.append(result)
        summary.append({k: v for k, v in result.items() if k not in ["y_pred","y_proba"]})
        print(f"    Accuracy: {result['Accuracy']} | ROC-AUC: {result['ROC_AUC']} | CV: {result['CV_Mean']}")

    results_df = pd.DataFrame(summary).sort_values("Accuracy", ascending=False)
    print(f"\n{'='*60}\nMODEL COMPARISON\n{'='*60}")
    print(results_df.to_string(index=False))

    best_name   = results_df.iloc[0]["Model"]
    best_result = next(r for r in all_results if r["Model"] == best_name)
    best_model  = models[best_name]

    print(f"\n🏆 Best Model: {best_name}")
    print(f"\n{classification_report(y_test, best_result['y_pred'], target_names=['Ham','Spam'])}")

    with open("models/spam_pipeline.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("models/best_model_name.txt", "w") as f:
        f.write(best_name)

    results_df.to_csv("outputs/model_results.csv", index=False)
    plot_confusion_matrix(y_test, best_result["y_pred"], best_name)
    plot_roc_curves(all_results, y_test)
    plot_top_tfidf_features(best_model)

    return best_model, results_df


if __name__ == "__main__":
    train()
