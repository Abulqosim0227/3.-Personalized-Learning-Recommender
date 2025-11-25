import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentBasedRecommender:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.course_features = None
        self.course_similarity = None
        self.courses_df = None

    def fit(self, courses_df):
        self.courses_df = courses_df.copy()

        self.courses_df['features'] = (
            self.courses_df['title'] + ' ' +
            self.courses_df['category'] + ' ' +
            self.courses_df['level'] + ' ' +
            self.courses_df['instructor']
        )

        self.course_features = self.vectorizer.fit_transform(self.courses_df['features'])
        self.course_similarity = cosine_similarity(self.course_features)

        return self

    def recommend_similar_courses(self, course_id, top_k=10):
        if self.courses_df is None:
            raise ValueError("Model not fitted. Call fit() first.")

        course_idx = self.courses_df[self.courses_df['course_id'] == course_id].index[0]

        sim_scores = list(enumerate(self.course_similarity[course_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_k+1]

        course_indices = [i[0] for i in sim_scores]
        similarities = [i[1] for i in sim_scores]

        recommendations = self.courses_df.iloc[course_indices].copy()
        recommendations['similarity_score'] = similarities

        return recommendations

    def recommend_by_category(self, category, user_level=None, top_k=10):
        filtered = self.courses_df[self.courses_df['category'] == category].copy()

        if user_level:
            filtered = filtered[filtered['level'] == user_level]

        filtered = filtered.sort_values('rating', ascending=False)
        return filtered.head(top_k)

    def recommend_for_user_interests(self, user_interests, user_level=None, top_k=10):
        filtered = self.courses_df[
            self.courses_df['category'].isin(user_interests)
        ].copy()

        if user_level:
            filtered = filtered[filtered['level'] == user_level]

        filtered = filtered.sort_values('rating', ascending=False)
        return filtered.head(top_k)
