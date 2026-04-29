import streamlit as st
import pandas as pd
import re
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score



# ---------------- TEXT CLEANING ---------------- #
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text


# ---------------- UI ---------------- #
st.title("📊 Sentiment Analysis App")
st.write("This app uses a built-in synthetic dataset")


# ---------------- SAMPLE REVIEWS ---------------- #
positive_reviews = [
    "Amazing product", "Excellent quality", "Loved it", "Works perfectly",
    "Highly recommend", "Very satisfied", "Great value for money",
    "Fantastic experience", "Superb build quality", "Absolutely wonderful",
    "Exceeded expectations", "Very happy with purchase"
]

negative_reviews = [
    "Very bad quality", "Worst product ever", "Totally useless",
    "Extremely disappointed", "Waste of money", "Poor performance",
    "Not worth buying", "Terrible experience", "Broke after one use",
    "Horrible product", "Very frustrating", "Cheap quality"
]

neutral_reviews = [
    "Average product", "It's okay", "Not bad", "Could be better",
    "Decent for the price", "Nothing special", "Works as expected",
    "Moderate quality", "Neither good nor bad", "Just okay"
]


# ---------------- DATA GENERATION ---------------- #
data = {"review": [], "rating": [], "sentiment": []}

for _ in range(1000):
    choice = random.choice(["positive", "negative", "neutral"])

    if choice == "positive":
        review = random.choice(positive_reviews)
        rating = random.choice([4, 5])

    elif choice == "negative":
        review = random.choice(negative_reviews)
        rating = random.choice([1, 2])

    else:
        review = random.choice(neutral_reviews)
        rating = 3

    variations = [
        review,
        review + "!",
        "I think " + review.lower(),
        review + " product",
        "Honestly, " + review.lower()
    ]

    data["review"].append(random.choice(variations))
    data["rating"].append(rating)
    data["sentiment"].append(choice)


df = pd.DataFrame(data)


# ---------------- VALIDATION ---------------- #
if "review" not in df.columns or "sentiment" not in df.columns:
    st.error("Dataset must contain 'review' and 'sentiment' columns")
    st.stop()


# ---------------- PREPROCESSING ---------------- #
df["cleaned"] = df["review"].apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["cleaned"])
y = df["sentiment"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)

st.success(f"Model trained successfully! 🎉")
st.info(f"📊 Accuracy: {acc:.2%}")

# ---------------- PREDICTION UI ---------------- #
st.subheader("🔍 Test Your Review")

user_input = st.text_area("Enter review text:")

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review")
    else:
        cleaned = clean_text(user_input)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == "positive":
            st.success("😊 Positive Sentiment")
        elif prediction == "negative":
            st.error("😡 Negative Sentiment")
        else:
            st.warning("😐 Neutral Sentiment")


# ---------------- SHOW DATA ---------------- #
if st.checkbox("Show dataset"):
    st.write(df)
