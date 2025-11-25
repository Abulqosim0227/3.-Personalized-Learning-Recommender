import pandas as pd

class RecommendationExplainer:
    def __init__(self):
        pass

    def explain_content_based(self, recommended_course, user_interests, user_level):
        reasons = []

        if recommended_course['category'] in user_interests:
            reasons.append(f"Matches your interest in {recommended_course['category']}")

        if recommended_course['level'] == user_level:
            reasons.append(f"Suitable for your {user_level} level")

        if recommended_course['rating'] >= 4.5:
            reasons.append(f"Highly rated ({recommended_course['rating']}/5.0)")

        if recommended_course['n_ratings'] > 1000:
            reasons.append(f"Popular course with {recommended_course['n_ratings']:,} ratings")

        if recommended_course['has_certificate']:
            reasons.append("Includes certificate upon completion")

        return reasons

    def explain_collaborative(self, recommended_course, similar_users_liked=None):
        reasons = []

        if similar_users_liked:
            reasons.append(f"Users similar to you rated this {similar_users_liked:.1f}/5.0")

        reasons.append(f"Based on your past learning patterns")

        return reasons

    def explain_hybrid(self, recommendation_row):
        reasons = []

        if recommendation_row['content_score'] > 0.7:
            reasons.append("Strong match with your interests and preferences")

        if recommendation_row['collab_score'] > 0.7:
            reasons.append("Highly recommended by users similar to you")

        if recommendation_row['rating'] >= 4.5:
            reasons.append(f"Top-rated course ({recommendation_row['rating']}/5.0)")

        if recommendation_row['hybrid_score'] > 0.8:
            reasons.append("Perfect fit based on multiple factors")

        return reasons

    def generate_explanation(self, course, user, method='hybrid', scores=None):
        explanation = {
            'course_title': course['title'],
            'course_category': course['category'],
            'reasons': []
        }

        if method == 'content':
            user_interests = [user.get('primary_interest'), user.get('secondary_interest')]
            user_level = user.get('experience_level')
            explanation['reasons'] = self.explain_content_based(course, user_interests, user_level)

        elif method == 'collaborative':
            explanation['reasons'] = self.explain_collaborative(course)

        elif method == 'hybrid' and scores:
            explanation['reasons'] = self.explain_hybrid(scores)

        explanation['confidence'] = scores.get('hybrid_score', 0.5) if scores else 0.5

        return explanation
