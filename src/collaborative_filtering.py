import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

class CollaborativeFilteringRecommender:
    def __init__(self, method='user-based'):
        self.method = method
        self.user_item_matrix = None
        self.similarity_matrix = None
        self.users = None
        self.courses = None

    def fit(self, interactions_df):
        self.user_item_matrix = interactions_df.pivot_table(
            index='user_id',
            columns='course_id',
            values='rating',
            fill_value=0
        )

        self.users = self.user_item_matrix.index.tolist()
        self.courses = self.user_item_matrix.columns.tolist()

        if self.method == 'user-based':
            self.similarity_matrix = cosine_similarity(self.user_item_matrix)
        else:
            self.similarity_matrix = cosine_similarity(self.user_item_matrix.T)

        return self

    def predict_rating(self, user_id, course_id, k=10):
        if user_id not in self.users or course_id not in self.courses:
            return 3.0

        user_idx = self.users.index(user_id)
        course_idx = self.courses.index(course_id)

        if self.method == 'user-based':
            user_similarities = self.similarity_matrix[user_idx]
            similar_users_idx = np.argsort(user_similarities)[::-1][1:k+1]

            ratings = self.user_item_matrix.iloc[similar_users_idx, course_idx].values
            similarities = user_similarities[similar_users_idx]

            non_zero_mask = ratings > 0
            if not np.any(non_zero_mask):
                return 3.0

            weighted_sum = np.sum(ratings[non_zero_mask] * similarities[non_zero_mask])
            similarity_sum = np.sum(similarities[non_zero_mask])

            if similarity_sum == 0:
                return 3.0

            return weighted_sum / similarity_sum
        else:
            course_similarities = self.similarity_matrix[course_idx]
            similar_courses_idx = np.argsort(course_similarities)[::-1][1:k+1]

            ratings = self.user_item_matrix.iloc[user_idx, similar_courses_idx].values
            similarities = course_similarities[similar_courses_idx]

            non_zero_mask = ratings > 0
            if not np.any(non_zero_mask):
                return 3.0

            weighted_sum = np.sum(ratings[non_zero_mask] * similarities[non_zero_mask])
            similarity_sum = np.sum(similarities[non_zero_mask])

            if similarity_sum == 0:
                return 3.0

            return weighted_sum / similarity_sum

    def recommend(self, user_id, top_k=10):
        if user_id not in self.users:
            return pd.DataFrame()

        user_idx = self.users.index(user_id)
        user_ratings = self.user_item_matrix.iloc[user_idx]

        unwatched_courses = user_ratings[user_ratings == 0].index.tolist()

        predictions = []
        for course_id in unwatched_courses:
            pred_rating = self.predict_rating(user_id, course_id)
            predictions.append({
                'course_id': course_id,
                'predicted_rating': pred_rating
            })

        recommendations = pd.DataFrame(predictions)
        recommendations = recommendations.sort_values('predicted_rating', ascending=False)

        return recommendations.head(top_k)
