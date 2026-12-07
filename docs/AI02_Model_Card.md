# Model Card — Ticket Priority Classifier (AI02 Baseline)

## 1. Overview
- **Model:** `Pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words="english"), LogisticRegression(max_iter=1000, random_state=42))`
- **Artifact:** `artifacts/ticket_priority_baseline.joblib`
- **Task:** Multi-class text classification (`Low`, `Medium`, `High`, `Critical`)
- **Code:** `src/ai_lab/ticket_classifier.py`

## 2. Data
- **Source:** Instructor-provided labelled support tickets CSV (`data/tickets.csv`).
- **Size:** 800 total samples (600 train / 200 test, stratified 75/25 split).
- **Features:** Combined `title`, `description`, and `channel` text fields.

## 3. Verified Metrics (`seed=42`)
- **5-Fold Stratified CV Macro-F1:** `0.9384 +/- 0.0247`
- **Test Accuracy:** `0.9050`
- **Per-class Test F1:** `Low`: `0.95`, `Medium`: `0.90`, `High`: `0.85`, `Critical`: `0.91`
- **Confusion Matrix (`Low`, `Medium`, `High`, `Critical`):** `[[59, 2, 0, 0], [4, 69, 3, 0], [0, 7, 38, 1], [0, 0, 2, 15]]`

## 4. Limitations & Intended Use
- Intended only as a fast, zero-cost classic ML baseline for AI02/AI03 comparison.
- Adjacent priority tiers (`Low` vs `Medium`, `Medium` vs `High`, `High` vs `Critical`) overlap when similar issue templates have different urgency modifiers or label noise.
- TF-IDF bag-of-words does not capture deep semantic context or sarcasm.
