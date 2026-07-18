import pandas as pd
import ast
from pathlib import Path

# --------------------------------------
# Paths
# --------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR /
    "data" /
    "processed" /
    "movies_merged.csv"
)

OUTPUT_DIR = (
    BASE_DIR /
    "data" /
    "processed"
)

# --------------------------------------
# Load data
# --------------------------------------

movies = pd.read_csv(
    INPUT_FILE
)

# --------------------------------------
# Helper Functions
# --------------------------------------

def extract_names(text):

    names = []

    for item in ast.literal_eval(text):
        names.append(
            item["name"]
        )

    return names


def extract_top_cast(text):

    cast_list = []

    counter = 0

    for actor in ast.literal_eval(text):

        if counter != 3:
            cast_list.append(
                actor["name"]
            )
            counter += 1
        else:
            break

    return cast_list


def extract_director(text):

    crew = ast.literal_eval(text)

    for person in crew:

        if person["job"] == "Director":
            return person["name"]

    return None

# --------------------------------------
# Feature Extraction
# --------------------------------------

movies["genres"] = (
    movies["genres"]
    .apply(extract_names)
)

movies["keywords"] = (
    movies["keywords"]
    .apply(extract_names)
)

movies["cast"] = (
    movies["cast"]
    .apply(extract_top_cast)
)

movies["director"] = (
    movies["crew"]
    .apply(extract_director)
)

# Remove crew column
movies.drop(
    columns=["crew"],
    inplace=True
)

# --------------------------------------
# Preview
# --------------------------------------

print("\nMovie Example")
print("-" * 50)

print(
    movies.iloc[0]
)

# --------------------------------------
# Save
# --------------------------------------

movies.to_csv(
    OUTPUT_DIR /
    "movies_features.csv",
    index=False
)

print(
    "\nFeature extraction completed successfully."
)