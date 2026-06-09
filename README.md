# AI Coach Recommender

A semantic recommendation system that matches users to the right coaching focus area based on their natural language input.

## How it works

1. Each coach description is converted into an embedding (384 numbers) using a local AI model
2. The user's input is embedded the same way
3. Dot product similarity is calculated between the user and all coaches
4. The top 3 closest matches are returned

## Tech used

- Python
- sentence-transformers (all-MiniLM-L6-v2)
- numpy

## How to run

pip install sentence-transformers numpy
python reccommender.py

Then type what you're looking for help with and get your top 3 coach matches :)
