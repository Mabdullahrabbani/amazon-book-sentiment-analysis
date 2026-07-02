# Amazon Book Sentiment Analysis

A machine learning project that classifies Amazon book reviews into **Positive**, **Negative**, and **Neutral** sentiments using TF-IDF vectorization and Logistic Regression, with hyperparameter tuning via GridSearchCV.

## Overview

This project builds a text classification pipeline that takes a raw book review as input and predicts its sentiment. It covers the full workflow — data loading, text vectorization, model training, hyperparameter tuning, evaluation, and a simple command-line tool for making predictions on new reviews.

## Dataset

The dataset consists of Amazon book reviews (`Books_small.json` / `Books_small_10000.json`), each containing review text and a star rating. Ratings were mapped into three sentiment classes:
- **Positive**
- **Negative**
- **Neutral**

## Approach

1. **Preprocessing** — Reviews were split into training and test sets.
2. **Vectorization** — Text was converted into numerical features using `TfidfVectorizer` with unigrams and bigrams (`ngram_range=(1, 2)`).
3. **Modeling** — A `LogisticRegression` classifier was trained on the TF-IDF vectors.
4. **Hyperparameter Tuning** — `GridSearchCV` was used to search over regularization strength (`C`) and class weighting to improve performance, particularly on the harder-to-classify Neutral class.
5. **Evaluation** — Performance was measured using per-class F1 scores, since the dataset is imbalanced (Neutral reviews are underrepresented compared to Positive and Negative).

## Results

| Class    | F1 Score |
|----------|----------|
| Positive | ~0.74    |
| Neutral  | ~0.57    |
| Negative | ~0.74    |

The Neutral class remains the most challenging to classify due to class imbalance and inherent ambiguity in neutral language.

## Project Structure

```
amazon-book-sentiment-analysis/
├── sentiment_analysis.ipynb   # Main notebook: data loading, training, evaluation
├── predict.py                 # CLI script to predict sentiment on new reviews
├── requirements.txt           # Python dependencies
└── README.md
```

## Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
Run through `sentiment_analysis.ipynb` to train the model and save it as `Sentiments_Model.pkl` and `TfidfVectorizer.pkl`.

### 3. Predict on a new review
```bash
python predict.py
```
You'll be prompted to enter a review, and the script will output the predicted sentiment.

## Tech Stack

- Python
- scikit-learn (TfidfVectorizer, LogisticRegression, GridSearchCV)
- pandas / NumPy

## Future Improvements

- Increase dataset size, particularly Neutral-labeled examples, to improve class balance
- Experiment with other models (SVM, Naive Bayes) for comparison
- Add a feedback loop to collect and retrain on misclassified reviews
- Deploy as a simple web app (Streamlit/Flask)

## Author

Abdullah
