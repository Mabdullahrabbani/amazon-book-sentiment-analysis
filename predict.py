import pickle

with open('Sentiments_Model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('TfidfVectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

review = input("Enter a book review: ")
review_vector = vectorizer.transform([review])
prediction = model.predict(review_vector)

print(f"Sentiment: {prediction[0]}")