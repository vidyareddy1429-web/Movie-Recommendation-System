import streamlit as st
import pandas as pd
from pathlib import Path
from recommender import recommend_movie

# 1. Configure the Web Page Title and Icon
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

# 2. Add Headers and Description
st.title("🎬 AI-Powered Movie Recommendation System")
st.write("Find your next favorite film! Choose a movie you love, and our Machine Learning model will suggest similar ones based on genre and plot alignment.")
st.markdown("---")

# 3. Load the dataset just to get the list of available titles for the dropdown
data_path = Path(__file__).resolve().parent / "movies.csv"
try:
    df = pd.read_csv(data_path)
    movie_list = df['title'].tolist()
except Exception as e:
    st.error(f"Could not load dataset from {data_path}: {e}")
    movie_list = []

# 4. Dropdown Selectbox for the User
if len(movie_list) > 0:
    selected_movie = st.selectbox(
        "Select or type a movie you've watched:",
        options=movie_list
    )

    # 5. Recommendation Button Action
    if st.button("Get Recommendations ✨"):
        with st.spinner("Analyzing movie plots and genres..."):
            # Call our backend machine learning function
            recommendations = recommend_movie(selected_movie)
            
        st.subheader("🍿 Recommended for You:")
        
        # Display the results cleanly
        for movie in recommendations:
            st.success(movie)
else:
    st.warning("Please make sure your dataset is configured correctly.")