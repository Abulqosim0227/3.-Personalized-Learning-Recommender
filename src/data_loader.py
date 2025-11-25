import pandas as pd
from pathlib import Path

class DataLoader:
    def __init__(self, data_dir='data/raw'):
        self.data_dir = Path(data_dir)

    def load_courses(self):
        return pd.read_csv(self.data_dir / 'courses.csv')

    def load_users(self):
        return pd.read_csv(self.data_dir / 'users.csv')

    def load_interactions(self):
        df = pd.read_csv(self.data_dir / 'interactions.csv')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df

    def load_all(self):
        courses = self.load_courses()
        users = self.load_users()
        interactions = self.load_interactions()
        return courses, users, interactions

    def get_user_item_matrix(self, interactions_df):
        matrix = interactions_df.pivot_table(
            index='user_id',
            columns='course_id',
            values='rating',
            fill_value=0
        )
        return matrix

    def get_interaction_stats(self, interactions_df):
        stats = {
            'total_interactions': len(interactions_df),
            'unique_users': interactions_df['user_id'].nunique(),
            'unique_courses': interactions_df['course_id'].nunique(),
            'avg_rating': interactions_df['rating'].mean(),
            'sparsity': 1 - (len(interactions_df) / (interactions_df['user_id'].nunique() * interactions_df['course_id'].nunique()))
        }
        return stats
