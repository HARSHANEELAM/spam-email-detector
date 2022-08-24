#!/usr/bin/env bash
# =============================================================================
# Backdated Git Setup — Spam Email Detector (August 2022)
# USAGE:
#   1. Set GITHUB_REMOTE below
#   2. Run: bash git_push.sh
# =============================================================================

set -e

GITHUB_REMOTE="https://github.com/HARSHANEELAM/spam-email-detector.git"
AUTHOR_NAME="HARSHANEELAM"
AUTHOR_EMAIL="harshaneelam5454@gmail.com"

echo "🔧 Initializing git repo..."
git init
git config user.name  "$AUTHOR_NAME"
git config user.email "$AUTHOR_EMAIL"

backdate_commit() {
    local DATE="$1"
    local MESSAGE="$2"
    GIT_AUTHOR_DATE="$DATE" \
    GIT_COMMITTER_DATE="$DATE" \
    git commit -m "$MESSAGE"
}

echo "📅 August commits..."

git add .gitignore requirements.txt
backdate_commit "2022-08-01T09:30:00" "Initial commit: project setup and requirements"

git add README.md
backdate_commit "2022-08-03T11:00:00" "Add README with project overview"

git add src/preprocess.py
backdate_commit "2022-08-06T14:00:00" "Add text preprocessing: cleaning, stemming, stopwords"

git add src/
backdate_commit "2022-08-09T10:30:00" "Add EDA: class distribution and message length analysis"

git add src/
backdate_commit "2022-08-11T15:00:00" "Add top words analysis and feature engineering"

git add src/train.py
backdate_commit "2022-08-13T09:00:00" "Add TF-IDF vectorizer with bigrams pipeline"

git add src/
backdate_commit "2022-08-16T11:30:00" "Add Naive Bayes and Logistic Regression classifiers"

git add src/
backdate_commit "2022-08-18T14:00:00" "Add Linear SVM and Random Forest classifiers"

git add src/
backdate_commit "2022-08-20T10:00:00" "Add ROC curves and confusion matrix plots"

git add src/
backdate_commit "2022-08-22T11:00:00" "Add top TF-IDF spam and ham indicator words plot"

git add templates/ app.py
backdate_commit "2022-08-24T13:30:00" "Add Flask web app with spam detection UI"

git add .
backdate_commit "2022-08-26T11:00:00" "Add example messages and probability progress bar"

git add .
backdate_commit "2022-08-29T16:00:00" "Final cleanup: update README with results and insights"

# ── Push ──────────────────────────────────────────────────────────────────────
echo "🚀 Pushing to GitHub..."
git remote add origin "$GITHUB_REMOTE"
git branch -M main
git push -u origin main

echo ""
echo "✅ Done! Check: $GITHUB_REMOTE"
