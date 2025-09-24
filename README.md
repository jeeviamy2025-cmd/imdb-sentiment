# IMDb Movie Review Sentiment Analysis

## Dataset
- 5,000 movie reviews (2,500 positive, 2,500 negative)
- Columns: `review` (text), `sentiment` (label)

## Preprocessing
- Converted text to lowercase
- Removed HTML tags
- Removed punctuation and non-letter characters
- Stored cleaned text in `clean_review`

## Model
- Multinomial Naive Bayes
- Features: Bag-of-Words using CountVectorizer (max 5,000 features)

## Results
- Accuracy on test set: 83.3%

## Files
- `naive_bayes_model.pkl` → Trained model
- `count_vectorizer.pkl` → Vectorizer
