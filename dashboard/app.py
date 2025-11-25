import sys
from pathlib import Path

current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd

from src.data_loader import DataLoader
from src.data_generator import DataGenerator
from src.content_based import ContentBasedRecommender
from src.collaborative_filtering import CollaborativeFilteringRecommender
from src.hybrid_recommender import HybridRecommender
from src.explainability import RecommendationExplainer

st.set_page_config(
    page_title="Learning Recommender",
    page_icon="📚",
    layout="wide"
)

@st.cache_data
def load_data():
    loader = DataLoader()
    try:
        courses, users, interactions = loader.load_all()
        return courses, users, interactions
    except:
        st.info("Generating sample data...")
        generator = DataGenerator(n_users=500, n_courses=200, n_interactions=5000)
        courses, users, interactions = generator.generate_all()
        return courses, users, interactions

@st.cache_resource
def load_models(_courses, _interactions):
    content_rec = ContentBasedRecommender()
    content_rec.fit(_courses)

    collab_rec = CollaborativeFilteringRecommender(method='user-based')
    collab_rec.fit(_interactions)

    hybrid_rec = HybridRecommender(content_rec, collab_rec, alpha=0.6)

    return content_rec, collab_rec, hybrid_rec

def main():
    st.title("Personalized Learning Recommender")
    st.markdown("AI-powered course recommendations with explainability")

    courses, users, interactions = load_data()
    content_rec, collab_rec, hybrid_rec = load_models(courses, interactions)
    explainer = RecommendationExplainer()

    tabs = st.tabs(["Get Recommendations", "Explore Courses", "Analytics", "About"])

    with tabs[0]:
        st.header("Get Personalized Recommendations")

        col1, col2 = st.columns(2)

        with col1:
            user_id = st.selectbox("Select User ID:", users['user_id'].unique())
            user = users[users['user_id'] == user_id].iloc[0]

            st.subheader("Your Profile")
            st.write(f"**Experience Level:** {user['experience_level']}")
            st.write(f"**Primary Interest:** {user['primary_interest']}")
            st.write(f"**Secondary Interest:** {user['secondary_interest']}")
            st.write(f"**Learning Style:** {user['learning_style']}")

        with col2:
            method = st.selectbox(
                "Recommendation Method:",
                ["Hybrid", "Content-Based", "Collaborative Filtering"]
            )

            top_k = st.slider("Number of recommendations:", 1, 20, 10)

        if st.button("Get Recommendations"):
            with st.spinner("Generating recommendations..."):
                user_interests = [user['primary_interest'], user['secondary_interest']]

                if method == "Content-Based":
                    recs = content_rec.recommend_for_user_interests(
                        user_interests,
                        user['experience_level'],
                        top_k=top_k
                    )
                elif method == "Collaborative Filtering":
                    recs = collab_rec.recommend(user_id, top_k=top_k)
                    recs = recs.merge(courses, on='course_id', how='left')
                else:
                    recs = hybrid_rec.recommend(
                        user_id,
                        user_interests,
                        user['experience_level'],
                        top_k=top_k
                    )

                st.subheader(f"Top {len(recs)} Recommendations for You")

                for idx, row in recs.iterrows():
                    with st.expander(f"{idx+1}. {row['title']} ({row['category']})"):
                        col1, col2 = st.columns([2, 1])

                        with col1:
                            st.write(f"**Level:** {row['level']}")
                            st.write(f"**Duration:** {row['duration_hours']} hours")
                            st.write(f"**Rating:** {row['rating']}/5.0 ({row['n_ratings']} ratings)")
                            st.write(f"**Instructor:** {row['instructor']}")

                            if method == "Hybrid" and 'hybrid_score' in row:
                                st.write(f"**Match Score:** {row['hybrid_score']:.2%}")

                            reasons = explainer.explain_content_based(
                                row,
                                user_interests,
                                user['experience_level']
                            )
                            if reasons:
                                st.write("**Why recommended:**")
                                for reason in reasons:
                                    st.write(f"- {reason}")

                        with col2:
                            if row['price'] == 0:
                                st.success("FREE")
                            else:
                                st.info(f"${row['price']}")

                            if row['has_certificate']:
                                st.write("Certificate")

    with tabs[1]:
        st.header("Explore Courses")

        category_filter = st.multiselect(
            "Filter by category:",
            courses['category'].unique()
        )

        level_filter = st.multiselect(
            "Filter by level:",
            courses['level'].unique()
        )

        filtered_courses = courses.copy()

        if category_filter:
            filtered_courses = filtered_courses[filtered_courses['category'].isin(category_filter)]

        if level_filter:
            filtered_courses = filtered_courses[filtered_courses['level'].isin(level_filter)]

        st.dataframe(
            filtered_courses[['title', 'category', 'level', 'duration_hours', 'rating', 'price']],
            use_container_width=True
        )

    with tabs[2]:
        st.header("Analytics Dashboard")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Courses", len(courses))
            st.metric("Total Users", len(users))

        with col2:
            st.metric("Total Interactions", len(interactions))
            st.metric("Avg Rating", f"{interactions['rating'].mean():.2f}")

        with col3:
            loader = DataLoader()
            stats = loader.get_interaction_stats(interactions)
            st.metric("Data Sparsity", f"{stats['sparsity']:.2%}")

        st.subheader("Course Distribution by Category")
        category_counts = courses['category'].value_counts()
        st.bar_chart(category_counts)

        st.subheader("Rating Distribution")
        rating_dist = interactions['rating'].value_counts().sort_index()
        st.bar_chart(rating_dist)

    with tabs[3]:
        st.header("About This Recommender System")

        st.markdown("""
        ### Features

        **Content-Based Filtering**
        - Recommends courses based on course features and metadata
        - Uses TF-IDF vectorization and cosine similarity
        - Considers category, level, instructor

        **Collaborative Filtering**
        - User-based and item-based approaches
        - Finds similar users/courses based on interaction patterns
        - Handles sparse data effectively

        **Hybrid Approach**
        - Combines both methods for better recommendations
        - Configurable weighting between approaches
        - Provides diverse and accurate results

        **Explainability**
        - Clear reasons for each recommendation
        - Transparency in the recommendation process
        - Builds user trust

        ### Metrics
        - Diversity: Variety of categories in recommendations
        - Novelty: Suggests non-obvious courses
        - Personalization: Tailored to individual preferences
        """)

if __name__ == "__main__":
    main()
