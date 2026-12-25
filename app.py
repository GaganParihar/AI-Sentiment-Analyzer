import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🤖"
)

@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

classifier = load_model()

st.title("🤖 AI Sentiment Analyzer")
st.write("Enter a sentence to analyze its sentiment.")

user_text = st.text_area(
    "Your text",
    placeholder="I love learning Agentic AI!"
)

if st.button("Analyze Sentiment"):
    if user_text.strip():
        result = classifier(user_text)[0]

        st.subheader("Analysis Result")
        st.write("Sentiment:", result["label"])
        st.write("Confidence:", f"{result['score'] * 100:.2f}%")

        if result["label"] == "POSITIVE":
            st.success("Positive sentiment detected!")
        else:
            st.error("Negative sentiment detected!")

    else:
        st.warning("Please enter some text.")
