import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    'text': [
        'Win money now',
        'Hello friend how are you',
        'Free entry in contest',
        'Let’s meet tomorrow',
        'Claim your prize now',
        'Are you coming to class'
    ],
    'label': [1, 0, 1, 0, 1, 0]  # 1 = spam, 0 = normal
}

df = pd.DataFrame(data)

# Vectorization (TEXT → NUMERICAL VECTOR)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model training
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction & accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Interactive prediction
print("\n--- Spam Detector ---")
user_input = input("Enter a message: ")

user_vector = vectorizer.transform([user_input])
prediction = model.predict(user_vector)

if prediction[0] == 1:
    print("Result: Spam Message 🚫")
else:
    print("Result: Not Spam ✅")
