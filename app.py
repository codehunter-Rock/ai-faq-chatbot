import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq = pd.read_csv("faq.csv")

vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(faq["question"])

print("AI FAQ Chatbot")
print("Type 'exit' to quit")

while True:
    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    user_vector = vectorizer.transform([user_input])

    similarity = cosine_similarity(user_vector, faq_vectors)

    index = similarity.argmax()

    print("Chatbot:", faq.iloc[index]["answer"])