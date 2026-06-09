from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

print("Model loaded Succesfully")

coaches = [
    {"name": "Feel more confident", "description": "I want to feel more confident in communicating, deciding, or putting myself forward"},
    {"name": "Get clearer", "description": "I want to get clearer about my next step - personally or professionally"},
    {"name": "Growth", "description": "Supports individuals in building new skills, gaining confidence, and accelerating professional growth within their current role"},
    {"name": "Handle stress better", "description": "I want to handle stress better and create healthier balance in my life"},
    {"name": "Manage distractions", "description": "I want to manage distractions, set priorities, and stay focused on what truly matters"},
    {"name": "Set realistic goals", "description": "I want to set realistic goals and actually follow through on them"},
    {"name": "Workplace Challenge", "description": "Helps users navigate difficult situations at work such as conflict, pressure, or uncertainty with practical strategies"},
    {"name": "Your AI Coach", "description": "Provides business coaching for anyone new to coaching or experienced as a coachee, expert in helping find their path and direction"},
]

coach_description = [coach["description"]for coach in coaches]
coach_embeddings = model.encode(coach_description)

print("Embeddings generated")
print(coach_embeddings.shape)

import numpy as np

user_input = input("Describe what you're looking for help with: ")

user_embedding = model.encode(user_input)

similarities = np.dot(coach_embeddings , user_embedding)

best_match_index = np.argmax(similarities)

top_3_indices = np.argsort(similarities)[::-1][:3]

print("\nTop 3 coaches for you:")
for i, idx in enumerate(top_3_indices):
    score = round(float(similarities[idx]) * 100, 1)
    print(f"{i+1}. {coaches[idx]['name']} - {score}% match")
   
