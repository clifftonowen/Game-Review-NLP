# Game Review NLP Projects 

This repository contains Natural Language Processing projects focused on analysing a large dataset of game reviews.

## Overview

We explore two main tasks using a dataset of over 4.2 million game reviews:

1.  **Sentiment Classification:** Determining if a review is positive or negative.
2.  **Game Identification:** Predicting the specific game being reviewed based only on the review text.

## Dataset Source

The dataset consists of approximately 4.2 million game reviews, including the game title (`app_name`), the review text (`cleaned_review_text`), and a sentiment score (`review_score`). 

## Project Structure

* **`/data/`**: Contains the raw dataset file (`multiple_games_cleaned_data.csv`). 
* **`/1_sentiment_classification/`**: Contains the code and fine-tuned model for the binary sentiment classification task.
* **`/2_game_identification/`**: Contains the code and fine-tuned model for the multi-class game identification task.

## Results Summary 

* **Sentiment Classification:** Achieved **94.9% accuracy** using a fine-tuned DistilBERT model.
* **Game Identification:** Achieved **60.7% accuracy** identifying the correct game among the **Top 1,232 most reviewed games**, also using a fine-tuned DistilBERT model.

## Future Work

Future plans include hyperparameter tuning for both models to potentially improve accuracy further.
