from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

print("Model loaded Succesfully")

coaches = [
    {"name": "Feel more confident", "description": "I want to feel more confident in communicating, deciding, or putting myself forward"},
    {"name": "Get clearer", "description": "I want to get clearer about my next step - personally or professionally"},
    {"name": "Growth", "description": "Supports individuals in building new skills, gaining confidence, and accelerating professional growth"},
    {"name": "Handle stress better", "description": "Helps with managing stress, anxiety and creating healthier work-life balance"},
    {"name": "Manage distractions", "description": "Helps with focus, managing distractions and building better productivity habits"},
    {"name": "Set realistic goals", "description": "Helps with setting achievable goals and building a clear action plan"},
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

print("\nTop 3 coaches for you: ")
for i,idx in enumerate(top_3_indices):
    print(f"{i+1}. {coaches[idx]['name']}")
   
