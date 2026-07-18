import pandas as pd
from pathlib import Path

# ---------------------------------------
# Paths
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR /
    "data" /
    "processed" /
    "movies_features.csv"
)

OUTPUT_DIR = (
    BASE_DIR /
    "data" /
    "processed"
)

# ---------------------------------------
# Load data
# ---------------------------------------

movies = pd.read_csv(
    INPUT_FILE
)

# ---------------------------------------
# Convert strings back to lists
# ---------------------------------------

movies["genres"] = movies["genres"].apply(eval)
movies["keywords"] = movies["keywords"].apply(eval)
movies["cast"] = movies["cast"].apply(eval)

# ---------------------------------------
# Clean spaces
# ---------------------------------------

def remove_spaces(items):

    return [
        item.replace(
            " ",
            ""
        )
        for item in items
    ]

movies["genres"] = (
    movies["genres"]
    .apply(remove_spaces)
)

movies["keywords"] = (
    movies["keywords"]
    .apply(remove_spaces)
)

movies["cast"] = (
    movies["cast"]
    .apply(remove_spaces)
)

movies["director"] = (
    movies["director"]
    .fillna("")
    .apply(
        lambda x:
        str(x).replace(
            " ",
            ""
        )
    )
)

# ---------------------------------------
# Overview to list
# ---------------------------------------

movies["overview"] = (
    movies["overview"]
    .apply(
        lambda x:
        x.split()
    )
)

# ---------------------------------------
# Create tags
# ---------------------------------------

movies["tags"] = (
    movies["overview"] +
    movies["genres"] +
    movies["keywords"] +
    movies["cast"] +
    movies["director"].apply(
        lambda x: [x]
    )
)

# ---------------------------------------
# Final dataset
# ---------------------------------------

final_movies = movies[
    [
        "movie_id",
        "title",
        "tags"
    ]
]

final_movies["tags"] = (
    final_movies["tags"]
    .apply(
        lambda x:
        " ".join(x)
    )
)

final_movies["tags"] = (
    final_movies["tags"]
    .str.lower()
)

# ---------------------------------------
# Save
# ---------------------------------------

final_movies.to_csv(
    OUTPUT_DIR /
    "movies_tags.csv",
    index=False
)

print(
    "\nTags created successfully."
)

print("\nExample:\n")

print(
    final_movies.iloc[0]
)