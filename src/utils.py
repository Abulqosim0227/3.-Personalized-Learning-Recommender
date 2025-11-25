import pickle
import json
from pathlib import Path

def save_model(model, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

def load_model(filepath):
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def save_json(data, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)

def load_json(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

def calculate_diversity(recommendations, courses_df):
    categories = recommendations.merge(courses_df, on='course_id')['category'].unique()
    return len(categories) / len(recommendations) if len(recommendations) > 0 else 0

def calculate_novelty(recommendations, popular_courses):
    novel_count = sum(1 for course_id in recommendations['course_id']
                     if course_id not in popular_courses)
    return novel_count / len(recommendations) if len(recommendations) > 0 else 0
