import pandas as pd
from pathlib import Path

# --------------------------------------
# Paths
# --------------------------------------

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

# --------------------------------------
# Load datasets
# --------------------------------------

movies = pd.read_csv(
    MOVIES_PATH
)

credits = pd.read_csv(
    CREDITS_PATH
)

# --------------------------------------
# Basic information
# --------------------------------------

print("\nMovies Dataset")
print("-" * 40)

print(
    "Shape:",
    movies.shape
)

print(
    "\nColumns:"
)

print(
    movies.columns.tolist()
)

print("\n")

print(
    "Credits Dataset"
)

print("-" * 40)

print(
    "Shape:",
    credits.shape
)

print(
    "\nColumns:"
)

print(
    credits.columns.tolist()
)