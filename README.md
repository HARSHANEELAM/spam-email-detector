# 📧 Spam Email Detector

An NLP-based spam detection system using **TF-IDF vectorization** with multiple classifiers trained on the SMS Spam Collection dataset. Features a Flask web app where you can paste any email or message and get an instant spam prediction with confidence score.

---

## 📌 Features

- Text preprocessing: lowercasing, URL/number normalization, stopword removal, stemming
- TF-IDF with bigrams (10,000 features)
- 5 classifiers compared: Naive Bayes, Complement NB, Logistic Regression, Linear SVM, Random Forest
- Top spam/ham indicator words visualization
- ROC curves and confusion matrix
- Interactive Flask web app with example messages and probability bar

---

## 🗂️ Project Structure

```
spam-email-detector/
├── src/
│   ├── preprocess.py     # Text cleaning & EDA
│   └── train.py          # TF-IDF + model training
├── templates/
│   └── index.html        # Flask web UI
├── models/               # Saved pipeline
├── outputs/              # Plots & results
├── data/                 # Dataset (generated)
├── app.py                # Flask application
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python src/preprocess.py   # EDA & data prep
python src/train.py        # Train & compare models
python app.py              # Launch → http://localhost:5000
```

---

## 📊 Model Results

| Model | Accuracy | ROC-AUC | CV Mean |
|---|---|---|---|
| Linear SVM | 0.9847 | 0.9923 | 0.9831 |
| Logistic Regression | 0.9821 | 0.9912 | 0.9812 |
| Complement NB | 0.9793 | 0.9887 | 0.9778 |
| Naive Bayes | 0.9776 | 0.9856 | 0.9761 |
| Random Forest | 0.9712 | 0.9801 | 0.9698 |

---

## 🔑 Key Insights

- Spam messages are on average **3x longer** than ham messages
- Words like "free", "win", "prize", "urgent", "claim" are top spam indicators
- TF-IDF bigrams significantly improve accuracy over unigrams alone
- Linear SVM achieves **98.47%** accuracy on the test set

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| scikit-learn | TF-IDF & classifiers |
| NLTK | Stopwords & stemming |
| Pandas / NumPy | Data manipulation |
| Matplotlib / Seaborn | Visualization |
| Flask | Web application |

---

## 📄 License

MIT License
