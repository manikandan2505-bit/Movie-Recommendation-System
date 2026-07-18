import pandas as pd
from pathlib import Path

# ------------------------------------
# Paths
# ------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MOVIES_PATH = (
    BASE_DIR /
    "data" /
    "raw" /
    "tmdb_5000_movies.csv"
)

CREDITS_PATH = (
    BASE_DIR /
    "data" /
    "raw" /
    "tmdb_5000_credits.csv"
)

# ------------------------------------
# Load datasets
# ------------------------------------

movies = pd.read_csv(
    MOVIES_PATH
)

credits = pd.read_csv(
    CREDITS_PATH
)

# ------------------------------------
# Merge datasets
# ------------------------------------

movies = movies.merge(
    credits,
    on="title"
)

# ------------------------------------
# Keep only required columns
# ------------------------------------

movies = movies[
    [
        "movie_id",
        "title",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew"
    ]
]

# ------------------------------------
# Remove missing values
# ------------------------------------

movies.dropna(
    inplace=True
)

# ------------------------------------
# Information
# ------------------------------------

print("\nDataset Shape")
print("-" * 40)
print(movies.shape)

print("\nColumns")
print("-" * 40)
print(movies.columns.tolist())

print("\nFirst Movie")
print("-" * 40)

print(
    movies.iloc[0]
)

# ------------------------------------
# Save intermediate dataset
# ------------------------------------

OUTPUT_PATH = (
    BASE_DIR /
    "data" /
    "processed"
)

OUTPUT_PATH.mkdir(
    exist_ok=True
)

movies.to_csv(
    OUTPUT_PATH /
    "movies_merged.csv",
    index=False
)

print(
    "\nMerged dataset saved successfully."
)