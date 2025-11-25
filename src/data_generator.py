import pandas as pd
import numpy as np
from pathlib import Path

class DataGenerator:
    def __init__(self, n_users=1000, n_courses=500, n_interactions=10000):
        self.n_users = n_users
        self.n_courses = n_courses
        self.n_interactions = n_interactions

        np.random.seed(42)

    def generate_courses(self):
        categories = ['Programming', 'Data Science', 'Business', 'Design', 'Marketing',
                     'Mathematics', 'Languages', 'Health', 'Music', 'Photography']

        levels = ['Beginner', 'Intermediate', 'Advanced']

        courses = []
        for i in range(self.n_courses):
            course = {
                'course_id': f'C{i:04d}',
                'title': f'Course {i}: {np.random.choice(categories)} Fundamentals',
                'category': np.random.choice(categories),
                'level': np.random.choice(levels),
                'duration_hours': np.random.randint(5, 100),
                'rating': round(np.random.uniform(3.0, 5.0), 1),
                'n_ratings': np.random.randint(10, 10000),
                'price': round(np.random.choice([0, 19.99, 49.99, 99.99, 199.99]), 2),
                'language': np.random.choice(['English', 'Spanish', 'French', 'German'], p=[0.7, 0.15, 0.1, 0.05]),
                'has_certificate': np.random.choice([True, False], p=[0.7, 0.3]),
                'instructor': f'Instructor_{np.random.randint(1, 100)}',
            }
            courses.append(course)

        return pd.DataFrame(courses)

    def generate_users(self):
        interests = ['Programming', 'Data Science', 'Business', 'Design', 'Marketing',
                    'Mathematics', 'Languages', 'Health', 'Music', 'Photography']

        users = []
        for i in range(self.n_users):
            user = {
                'user_id': f'U{i:04d}',
                'age': np.random.randint(18, 65),
                'experience_level': np.random.choice(['Beginner', 'Intermediate', 'Advanced']),
                'primary_interest': np.random.choice(interests),
                'secondary_interest': np.random.choice(interests),
                'learning_style': np.random.choice(['Visual', 'Auditory', 'Kinesthetic']),
                'time_available_hours': np.random.randint(2, 20),
                'budget': round(np.random.choice([50, 100, 200, 500, 1000]), 2),
            }
            users.append(user)

        return pd.DataFrame(users)

    def generate_interactions(self, users_df, courses_df):
        interactions = []

        user_ids = users_df['user_id'].values
        course_ids = courses_df['course_id'].values

        for _ in range(self.n_interactions):
            user_idx = np.random.randint(0, len(user_ids))
            course_idx = np.random.randint(0, len(course_ids))

            user = users_df.iloc[user_idx]
            course = courses_df.iloc[course_idx]

            base_rating = 3.0

            if user['primary_interest'] == course['category']:
                base_rating += 1.5
            elif user['secondary_interest'] == course['category']:
                base_rating += 0.5

            if user['experience_level'] == course['level']:
                base_rating += 0.5

            rating = min(5.0, max(1.0, base_rating + np.random.normal(0, 0.5)))

            interaction = {
                'user_id': user_ids[user_idx],
                'course_id': course_ids[course_idx],
                'rating': round(rating, 1),
                'completed': np.random.choice([True, False], p=[0.6, 0.4]),
                'progress': np.random.randint(0, 101) if np.random.random() > 0.3 else 100,
                'time_spent_hours': round(np.random.uniform(1, course['duration_hours']), 1),
                'timestamp': pd.Timestamp.now() - pd.Timedelta(days=np.random.randint(1, 365))
            }
            interactions.append(interaction)

        return pd.DataFrame(interactions)

    def generate_all(self, output_dir='data/raw'):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        print("Generating courses...")
        courses_df = self.generate_courses()
        courses_df.to_csv(output_path / 'courses.csv', index=False)

        print("Generating users...")
        users_df = self.generate_users()
        users_df.to_csv(output_path / 'users.csv', index=False)

        print("Generating interactions...")
        interactions_df = self.generate_interactions(users_df, courses_df)
        interactions_df.to_csv(output_path / 'interactions.csv', index=False)

        print(f"\nGenerated:")
        print(f"  - {len(courses_df)} courses")
        print(f"  - {len(users_df)} users")
        print(f"  - {len(interactions_df)} interactions")

        return courses_df, users_df, interactions_df
