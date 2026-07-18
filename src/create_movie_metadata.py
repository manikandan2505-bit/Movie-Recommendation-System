import pandas as pd
from pathlib import Path

# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MOVIES_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "tmdb_5000_movies.csv"
)

EXPORTS_DIR = (
    BASE_DIR
    / "exports"
)

EXPORTS_DIR.mkdir(
    exist_ok=True
)

OUTPUT_PATH = (
    EXPORTS_DIR
    / "movie_metadata.csv"
)

# ==================================================
# LOAD DATASET
# ==================================================

movies = pd.read_csv(
    MOVIES_PATH
)

# ==================================================
# SELECT USEFUL METADATA
# ==================================================

metadata = movies[
    [
        "title",
        "overview",
        "vote_average",
        "vote_count",
        "release_date",
        "original_language",
        "popularity",
        "runtime"
    ]
].copy()

# ==================================================
# CREATE RELEASE YEAR
# ==================================================

metadata["release_year"] = (
    pd.to_datetime(
        metadata["release_date"],
        errors="coerce"
    )
    .dt.year
)

# ==================================================
# RENAME COLUMNS
# ==================================================

metadata.rename(
    columns={
        "vote_average": "rating",
        "original_language": "language"
    },
    inplace=True
)

# ==================================================
# REMOVE INVALID ROWS
# ==================================================

metadata.dropna(
    subset=["title"],
    inplace=True
)

# Remove duplicate movie titles
metadata = (
    metadata
    .sort_values(
        by="vote_count",
        ascending=False
    )
    .drop_duplicates(
        subset=["title"]
    )
)

# ==================================================
# SAVE
# ==================================================

metadata.to_csv(
    OUTPUT_PATH,
    index=False
)

print(
    "\nMovie metadata created successfully."
)

print(
    f"\nSaved to:\n{OUTPUT_PATH}"
)

print(
    "\nTotal movies:",
    len(metadata)
)

print(
    "\nColumns:"
)

print(
    metadata.columns.tolist()
)