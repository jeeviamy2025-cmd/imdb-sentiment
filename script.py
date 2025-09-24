import pandas as pd
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib

# Load the 5k dataset (relative path: same folder as this script)
sampled = pd.read_csv("imdb_5k.csv")

# Function to clean text
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r"<.*?>", " ", text)  # remove HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)  # remove non-letters
    text = re.sub(r"\s+", " ", text).strip()  # remove extra spaces
    return text

# Apply cleaning
sampled['clean_review'] = sampled['review'].apply(clean_text)

# Check first 5 rows
print(sampled[['review', 'clean_review']].head())

# Vectorize text
vectorizer = CountVectorizer(max_features=5000)  # limit to 5000 most frequent words
X = vectorizer.fit_transform(sampled['clean_review'])
y = sampled['sentiment']

# Check shape of feature matrix
print("Shape of feature matrix:", X.shape)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Multinomial Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("✅ Accuracy on test set:", accuracy)

# Save the model and vectorizer (relative paths: same folder)
joblib.dump(model, "naive_bayes_model.pkl")
joblib.dump(vectorizer, "count_vectorizer.pkl")

print("✅ Model and vectorizer saved successfully")


