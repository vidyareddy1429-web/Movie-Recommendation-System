import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load the movie dataset
df = pd.read_csv("movies.csv")

# 2. Clean columns and avoid missing values
for col in ["title", "genre", "description"]:
    if col in df.columns:
        df[col] = df[col].fillna("").astype(str).str.strip()

df["title_lower"] = df["title"].str.lower()

# 3. Combine features to create a "metadata soup" or combined text
def combine_features(row):
    return f"{row['genre']} {row['description']}"

if "combined_features" not in df.columns:
    df["combined_features"] = df.apply(combine_features, axis=1)

# 4. Vectorize the combined text features
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['combined_features'])

# 5. Compute the Cosine Similarity Matrix (compares every movie to every other movie)
similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

def recommend_movie(movie_title):
    movie_title_lower = str(movie_title).strip().lower()
    
    matched = df[df['title_lower'] == movie_title_lower]
    if matched.empty:
        return ["Movie not found in the database. Please try another one!"]
    
    movie_idx = matched.index[0]
    similarity_scores = list(enumerate(similarity_matrix[movie_idx]))
    sorted_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    top_recommendations = []
    for recommended_movie_idx, _ in sorted_movies[1:4]:
        movie_title = df.iloc[recommended_movie_idx]['title']
        movie_genre = df.iloc[recommended_movie_idx]['genre']
        top_recommendations.append(f"{movie_title} ({movie_genre})")

    if not top_recommendations:
        return ["No recommendations available."]

    return top_recommendations

# Local Terminal Test Loop
if __name__ == "__main__":
    print("\n🎬 Movie Recommendation System Ready!")
    print("Available Movies:", list(df['title'].values))
    print("-" * 50)
    
    test_movie = input("\nEnter a movie title from the list above: ")
    predictions = recommend_movie(test_movie)
    
    print("\n✨ Top Recommendations for you:")
    for movie in predictions:
        print(f"👉 {movie}")