# Game Identification from Review Text 

This project fine-tunes a DistilBERT model to predict which game is being reviewed, based solely on the text content of the review.

## Goal

The goal is to identify the correct game title among the top 1,232 most reviewed games in the dataset, given only the review text.

## Model & Results

* **Model:** `distilbert-base-uncased` fine-tuned on reviews from the top 1,232 games.
* **Performance:** Achieved **60.7% accuracy** and **0.608 weighted F1-score** on the held-out test set for identifying the correct game out of 1,232 possibilities.

## How to Use the Pre-trained Weights 

You can load and use this model for prediction. Note that the model outputs a numerical label ID, which needs to be converted back to the game name. You'll need the `datasets` library for the label mapping. (`pip install transformers torch datasets`)

```python
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
from datasets import ClassLabel
import pandas as pd 

# --- Recreate the Label Mapping ---
# Load the original dataset to get the game list
print("Loading dataset to create label mapping...")
full_dataset = load_dataset('csv', data_files='../data/multiple_games_cleaned_data.csv')
full_dataset = full_dataset['train']
df = full_dataset.to_pandas()
game_counts = df['app_name'].value_counts()

NUM_GAMES_TO_KEEP = 1232 # This MUST match the number used during training
top_games = game_counts.index[:NUM_GAMES_TO_KEEP].tolist()

# Create the ClassLabel object used during training
game_labels = ClassLabel(names=top_games)
# --- End Label Mapping Recreation ---


# Path to the saved model directory within this folder
model_path = "./game_identifier_model" 

# Load the fine-tuned model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Create a text classification pipeline
classifier_pipeline = pipeline("text-classification", model=model, tokenizer=tokenizer)

# Example usage
review = "Fighting dragons and shouting Fus Ro Dah never gets old. So much to explore!"
prediction = classifier_pipeline(review)[0] # Get the top prediction

# Convert the numerical label back to the game name
predicted_label_id = int(prediction['label'].split('_')[1]) # Extracts the number from 'LABEL_XYZ'
predicted_game_name = game_labels.int2str(predicted_label_id)

print(f"Review: '{review}'")
print(f"Predicted Game: {predicted_game_name}")
print(f"Confidence: {prediction['score']:.4f}")
# Example Output: Predicted Game: The Elder Scrolls V: Skyrim