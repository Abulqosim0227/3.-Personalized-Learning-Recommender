import pandas as pd
import numpy as np

class HybridRecommender:
    def __init__(self, content_recommender, collaborative_recommender, alpha=0.5):
        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender
        self.alpha = alpha

    def recommend(self, user_id, user_interests, user_level, top_k=10):
        content_recs = self.content_recommender.recommend_for_user_interests(
            user_interests, user_level, top_k=top_k*2
        )

        collab_recs = self.collaborative_recommender.recommend(user_id, top_k=top_k*2)

        if content_recs.empty and collab_recs.empty:
            return pd.DataFrame()

        if collab_recs.empty:
            return content_recs.head(top_k)

        if content_recs.empty:
            merged = collab_recs.merge(
                self.content_recommender.courses_df,
                on='course_id',
                how='left'
            )
            return merged.head(top_k)

        content_recs['content_score'] = content_recs['rating'] / 5.0

        collab_recs = collab_recs.merge(
            self.content_recommender.courses_df[['course_id', 'rating']],
            on='course_id',
            how='left'
        )
        collab_recs['collab_score'] = collab_recs['predicted_rating'] / 5.0

        all_courses = set(content_recs['course_id'].tolist() + collab_recs['course_id'].tolist())

        hybrid_scores = []
        for course_id in all_courses:
            content_score = content_recs[content_recs['course_id'] == course_id]['content_score'].values
            collab_score = collab_recs[collab_recs['course_id'] == course_id]['collab_score'].values

            content_score = content_score[0] if len(content_score) > 0 else 0
            collab_score = collab_score[0] if len(collab_score) > 0 else 0

            hybrid_score = self.alpha * content_score + (1 - self.alpha) * collab_score

            hybrid_scores.append({
                'course_id': course_id,
                'hybrid_score': hybrid_score,
                'content_score': content_score,
                'collab_score': collab_score
            })

        recommendations = pd.DataFrame(hybrid_scores)
        recommendations = recommendations.sort_values('hybrid_score', ascending=False)

        recommendations = recommendations.merge(
            self.content_recommender.courses_df,
            on='course_id',
            how='left'
        )

        return recommendations.head(top_k)
