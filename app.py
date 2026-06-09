from flask import Flask, request, jsonify, render_template_string
from sentence_transformers import SentenceTransformer
import numpy as np

app = Flask(__name__)
model = SentenceTransformer('all-MiniLM-L6-v2')

coaches = [
    {"name": "Feel more confident", "description": "I want to feel more confident in communicating, deciding, or putting myself forward"},
    {"name": "Get clearer", "description": "I want to get clearer about my next step - personally or professionally"},
    {"name": "Growth", "description": "Supports individuals in building new skills, gaining confidence, and accelerating professional growth"},
    {"name": "Handle stress better", "description": "I want to handle stress better and create healthier balance in my life"},
    {"name": "Manage distractions", "description": "I want to manage distractions, set priorities, and stay focused on what truly matters"},
    {"name": "Set realistic goals", "description": "I want to set realistic goals and actually follow through on them"},
    {"name": "Workplace Challenge", "description": "Helps users navigate difficult situations at work such as conflict, pressure, or uncertainty"},
    {"name": "Your AI Coach", "description": "Provides business coaching for anyone new to coaching or experienced as a coachee"},
]

coach_descriptions = [c["description"] for c in coaches]
coach_embeddings = model.encode(coach_descriptions)

@app.route('/')
def home():
    return render_template_string(open('index.html').read())

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.json
    user_input = data.get('input', '')
    if not user_input:
        return jsonify({"error": "No input provided"})
    user_embedding = model.encode(user_input)
    similarities = np.dot(coach_embeddings, user_embedding)
    top_3_indices = np.argsort(similarities)[::-1][:3]
    results = []
    for idx in top_3_indices:
        score = round(float(similarities[idx]) * 100, 1)
        if score < 30:
            break
        results.append({"coach": coaches[idx]["name"], "score": score, "description": coaches[idx]["description"]})
    if not results:
        return jsonify({"message": "No strong match found. Try describing your situation differently."})
    return jsonify({"recommendations": results})

if __name__ == '__main__':
    app.run(debug=True)