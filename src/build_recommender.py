import pandas as pd
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------
# Paths
# ----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR /
    "data" /
    "processed" /
    "movies_tags.csv"
)

EXPORT_DIR = (
    BASE_DIR /
    "exports"
)

EXPORT_DIR.mkdir(
    exist_ok=True
)

# ----------------------------------------
# Load Data
# ----------------------------------------

movies = pd.read_csv(
    INPUT_FILE
)

print(
    f"Loaded {len(movies)} movies"
)

# ----------------------------------------
# Vectorization
# ----------------------------------------

vectorizer = CountVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = vectorizer.fit_transform(
    movies["tags"]
).toarray()

print(
    f"Vector Shape: {vectors.shape}"
)

# ----------------------------------------
# Similarity Matrix
# ----------------------------------------

similarity = cosine_similarity(
    vectors
)

print(
    f"Similarity Matrix Shape: {similarity.shape}"
)

# ----------------------------------------
# Save Files
# ----------------------------------------

with open(
    EXPORT_DIR / "movies.pkl",
    "wb"
) as f:

    pickle.dump(
        movies,
        f
    )

with open(
    EXPORT_DIR / "similarity.pkl",
    "wb"
) as f:

    pickle.dump(
        similarity,
        f
    )

print(
    "\nRecommendation engine built successfully."
)

print(
    "\nFiles generated:"
)

print(
    "- movies.pkl"
)

print(
    "- similarity.pkl"
)