"""
Spam Email Detector — Text Preprocessing & EDA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from collections import Counter

os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)
sns.set_theme(style="whitegrid")

# Download NLTK data
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

STOPWORDS = set(stopwords.words("english"))
stemmer   = PorterStemmer()


def load_data() -> pd.DataFrame:
    """Load SMS Spam Collection dataset."""
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    try:
        df = pd.read_csv(url, sep="\t", header=None, names=["label","text"])
        df["label_num"] = (df["label"] == "spam").astype(int)
        print(f"✅ Loaded {len(df)} messages")
    except Exception:
        print("⚠️  Generating synthetic dataset...")
        df = _make_synthetic_data()
    return df


def _make_synthetic_data(n=5572) -> pd.DataFrame:
    np.random.seed(42)
    spam_texts = [
        "WINNER! You have been selected for a FREE prize. Call now to claim!",
        "Congratulations! You won $1000 gift card. Click here to redeem now.",
        "URGENT: Your account will be suspended. Verify now at this link.",
        "FREE entry to win fabulous cash prizes. Text WIN to 80086 now!",
        "You have been chosen for a cash reward. Reply YES to claim $500.",
        "Alert: Suspicious login detected. Verify your account immediately.",
        "Exclusive offer! Get 90% off today only. Limited time deal click now!",
        "Your mobile number won a lottery prize of $5000. Call 09061234567.",
    ]
    ham_texts = [
        "Hey, are you free tonight for dinner?",
        "Can you pick up some milk on your way home?",
        "The meeting has been rescheduled to 3pm tomorrow.",
        "Happy birthday! Hope you have a wonderful day.",
        "Thanks for your help with the project yesterday.",
        "I will be late by 15 minutes, traffic is bad.",
        "Did you watch the game last night? It was amazing!",
        "Reminder: dentist appointment at 2pm on Friday.",
    ]
    n_spam = int(n * 0.13)
    n_ham  = n - n_spam
    texts  = ([spam_texts[i % len(spam_texts)] for i in range(n_spam)] +
              [ham_texts[i  % len(ham_texts)]  for i in range(n_ham)])
    labels = ["spam"] * n_spam + ["ham"] * n_ham
    df = pd.DataFrame({"label": labels, "text": texts})
    df["label_num"] = (df["label"] == "spam").astype(int)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [stemmer.stem(w) for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text_length"]  = df["text"].str.len()
    df["word_count"]   = df["text"].str.split().str.len()
    df["num_digits"]   = df["text"].str.count(r"\d")
    df["num_upper"]    = df["text"].str.count(r"[A-Z]")
    df["num_special"]  = df["text"].str.count(r"[!$?]")
    df["clean_text"]   = df["text"].apply(clean_text)
    return df


def plot_class_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    counts = df["label"].value_counts()
    axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%",
                colors=["#2ecc71","#e74c3c"], startangle=90)
    axes[0].set_title("Spam vs Ham Distribution")

    df.groupby("label")["text_length"].plot.hist(ax=axes[1], bins=40, alpha=0.6)
    axes[1].set_title("Message Length by Label")
    axes[1].set_xlabel("Message Length")
    axes[1].legend(["Ham","Spam"])

    plt.tight_layout()
    plt.savefig("outputs/class_distribution.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/class_distribution.png")


def plot_feature_analysis(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    features = ["word_count","num_digits","num_special"]
    titles   = ["Word Count","Number of Digits","Special Characters (!$?)"]

    for ax, feat, title in zip(axes, features, titles):
        for label, color in [("ham","#2ecc71"),("spam","#e74c3c")]:
            df[df["label"]==label][feat].plot.hist(
                ax=ax, bins=30, alpha=0.6, color=color, label=label
            )
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    plt.savefig("outputs/feature_analysis.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/feature_analysis.png")


def plot_top_words(df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, label, color, title in zip(
        axes,
        ["spam","ham"],
        ["#e74c3c","#2ecc71"],
        ["Top 20 Words in SPAM","Top 20 Words in HAM"]
    ):
        words = " ".join(df[df["label"]==label]["clean_text"]).split()
        common = Counter(words).most_common(20)
        words_, counts = zip(*common)
        ax.barh(words_[::-1], counts[::-1], color=color, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("Frequency")

    plt.tight_layout()
    plt.savefig("outputs/top_words.png", dpi=150)
    plt.close()
    print("✅ Saved: outputs/top_words.png")


if __name__ == "__main__":
    df = load_data()
    df = add_features(df)
    print(f"\nSpam rate: {df['label_num'].mean():.2%}")
    print(f"Avg spam length: {df[df['label']=='spam']['text_length'].mean():.0f} chars")
    print(f"Avg ham  length: {df[df['label']=='ham']['text_length'].mean():.0f} chars")
    plot_class_distribution(df)
    plot_feature_analysis(df)
    plot_top_words(df)
    df.to_csv("data/spam_dataset.csv", index=False)
    print("\n✅ EDA complete! Data saved to data/spam_dataset.csv")
