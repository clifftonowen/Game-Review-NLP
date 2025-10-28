# Sentiment Classification of Game Reviews 

This project fine-tunes a DistilBERT model to classify game reviews as either positive or negative.

## Goal

The goal is to accurately predict the sentiment (positive/negative) expressed in a given game review text.

## Model & Results

* **Model:** `distilbert-base-uncased` fine-tuned on ~4.2 million game reviews.
* **Performance:** Achieved **94.9% accuracy** and **0.949 F1-score** on the held-out test set.

## How to Use the Pre-trained Weights 

You can easily load and use the fine-tuned model using the Hugging Face `transformers` library. Make sure you have `transformers` and `torch` installed (`pip install transformers torch`).

```python
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer

# Path to the saved model directory within this folder
model_path = "./sentiment_model" 

# Load the fine-tuned model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Create a sentiment analysis pipeline
sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

# Example usage
review = "This game is absolutely amazing! The graphics are stunning."
result = sentiment_pipeline(review)

print(result)
# Expected output similar to: [{'label': 'LABEL_1', 'score': 0.99...}]
# LABEL_1 corresponds to positive, LABEL_0 corresponds to negative.