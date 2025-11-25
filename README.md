# Personalized Learning Recommender

AI-powered course recommendation system combining content-based and collaborative filtering with explainability features.

## Overview

This project builds a comprehensive recommendation engine for EdTech platforms using multiple recommendation strategies to suggest personalized learning paths.

### Key Features

- Content-based filtering using TF-IDF and cosine similarity
- Collaborative filtering (user-based and item-based)
- Hybrid recommendation engine
- Explainable recommendations
- Interactive dashboard
- Handles sparse data matrices

## Project Structure

```
3. Personalized Learning Recommender/
├── data/
│   ├── raw/                    # Generated course and user data
│   └── processed/              # Processed datasets
├── notebooks/                  # Jupyter notebooks for analysis
├── src/
│   ├── data_generator.py       # Generate synthetic data
│   ├── data_loader.py          # Load and process data
│   ├── content_based.py        # Content-based recommender
│   ├── collaborative_filtering.py
│   ├── hybrid_recommender.py   # Hybrid approach
│   ├── explainability.py       # Recommendation explanations
│   └── utils.py
├── models/                     # Saved models
├── dashboard/
│   └── app.py                  # Streamlit interface
├── requirements.txt
└── README.md
```

## Installation

```bash
cd "3. Personalized Learning Recommender"
pip install -r requirements.txt
```

## Quick Start

### Generate Data

```python
from src.data_generator import DataGenerator

generator = DataGenerator(n_users=1000, n_courses=500, n_interactions=10000)
courses, users, interactions = generator.generate_all()
```

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

## Recommendation Methods

### 1. Content-Based Filtering

Recommends courses based on:
- Course category and topic
- Difficulty level
- Instructor
- Course metadata

Uses TF-IDF vectorization to create course feature vectors and cosine similarity to find similar courses.

### 2. Collaborative Filtering

Two approaches:
- **User-based**: Find similar users and recommend what they liked
- **Item-based**: Find similar courses based on rating patterns

Handles sparse matrices effectively using cosine similarity.

### 3. Hybrid Recommender

Combines both approaches with configurable weighting:
```python
hybrid_score = alpha * content_score + (1 - alpha) * collab_score
```

Provides balanced recommendations leveraging strengths of both methods.

## Explainability

Each recommendation comes with clear reasons:
- "Matches your interest in Data Science"
- "Suitable for your Intermediate level"
- "Highly rated (4.8/5.0)"
- "Users similar to you rated this 4.5/5.0"

## Usage Examples

### Content-Based Recommendations

```python
from src.content_based import ContentBasedRecommender

content_rec = ContentBasedRecommender()
content_rec.fit(courses)

recommendations = content_rec.recommend_for_user_interests(
    user_interests=['Data Science', 'Programming'],
    user_level='Intermediate',
    top_k=10
)
```

### Collaborative Filtering

```python
from src.collaborative_filtering import CollaborativeFilteringRecommender

collab_rec = CollaborativeFilteringRecommender(method='user-based')
collab_rec.fit(interactions)

recommendations = collab_rec.recommend(user_id='U0001', top_k=10)
```

### Hybrid Recommendations

```python
from src.hybrid_recommender import HybridRecommender

hybrid_rec = HybridRecommender(content_rec, collab_rec, alpha=0.6)

recommendations = hybrid_rec.recommend(
    user_id='U0001',
    user_interests=['Data Science'],
    user_level='Intermediate',
    top_k=10
)
```

## Data Schema

### Courses
- course_id, title, category, level
- duration_hours, rating, n_ratings
- price, language, has_certificate, instructor

### Users
- user_id, age, experience_level
- primary_interest, secondary_interest
- learning_style, time_available_hours, budget

### Interactions
- user_id, course_id, rating
- completed, progress, time_spent_hours, timestamp

## Evaluation Metrics

- Precision@K: Relevance of top-k recommendations
- Recall@K: Coverage of relevant items
- Diversity: Variety of categories recommended
- Novelty: Non-obvious recommendations
- Sparsity: Data coverage

## Technical Highlights

**Sparse Matrix Handling**
- Efficiently processes user-item matrices
- Handles cold-start problems
- Scalable to large datasets

**Similarity Metrics**
- Cosine similarity for users and items
- TF-IDF for content features
- Weighted combinations

**Real-world Features**
- User profiling
- Temporal dynamics
- Interaction tracking
- Budget constraints

## Future Enhancements

- Deep learning models (Neural Collaborative Filtering)
- Sequential recommendations (RNN/LSTM)
- Multi-armed bandit for exploration
- Real-time updates
- A/B testing framework
- Context-aware recommendations
- Social learning features

## Business Impact

Demonstrates skills in:
- Recommendation systems
- Sparse data handling
- Hybrid ML approaches
- Explainable AI
- Production-ready code
- Interactive dashboards

## References

- Collaborative Filtering: Netflix Prize
- Content-Based: TF-IDF and Cosine Similarity
- Hybrid Methods: Research papers on recommendation systems
- Explainability: Interpretable ML practices

## License

MIT License
