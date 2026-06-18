# 🎬 ML Movie Recommendation System

An artificial intelligence-driven recommendation engine that utilizes Content-Based Filtering algorithms to suggest personalized movie choices. This project focuses on converting unstructured textual metadata (genres, descriptions, keywords) into high-dimensional vector matrices to calculate semantic similarities.

---

## 🚀 Core Features
* **Metadata Fusion (Tag Construction):** Merges distinct text features (genres, overview, keywords, cast) into a unified descriptive tag string per movie.
* **TF-IDF Matrix Vectorization:** Tokenizes and scales word weights within text descriptions into spatial coordinate values using Scikit-Learn.
* **Cosine Similarity Engine:** Calculates the angular distance between vectors to instantly locate the top 5 closest matching movie tracks.
* **Interactive Dynamic UI:** Built completely with Streamlit, enabling users to choose films via a searchable dropdown list and view recommendations instantly.

---

## 🛠️ Tech Stack & Architecture
* **Language:** Python 3.x
* **Machine Learning Pipelines:** Scikit-Learn (Feature Extraction & Metrics)
* **Data Engineering Stack:** Pandas & NumPy
* **Frontend Dashboard Layer:** Streamlit (Web App Framework)
* **Model Preservation Engine:** Pickle (Serialization for matrix deployment files)

---

## 💻 How To Run the Application

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/raghava757/Movie-Recommendation-System.git](https://github.com/raghava757/Movie-Recommendation-System.git)

