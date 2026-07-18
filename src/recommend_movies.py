import pickle
from pathlib import Path

# -------------------------------------
# Paths
# -------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MOVIES_FILE = (
    BASE_DIR /
    "exports" /
    "movies.pkl"
)

SIMILARITY_FILE = (
    BASE_DIR /
    "exports" /
    "similarity.pkl"
)

# -------------------------------------
# Load Data
# -------------------------------------

with open(
    MOVIES_FILE,
    "rb"
) as f:

    movies = pickle.load(f)

with open(
    SIMILARITY_FILE,
    "rb"
) as f:

    similarity = pickle.load(f)

# -------------------------------------
# Recommendation Function
# -------------------------------------

def recommend(movie_name):

    movie_name = movie_name.lower()

    matching_movies = movies[
        movies["title"]
        .str.lower()
        == movie_name
    ]

    if matching_movies.empty:

        print(
            "\nMovie not found."
        )

        return

    movie_index = matching_movies.index[0]

    distances = similarity[
        movie_index
    ]

    recommended_movies = sorted(
        list(
            enumerate(
                distances
            )
        ),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print(
        f"\nRecommendations for '{matching_movies.iloc[0]['title']}':\n"
    )

    for i, movie in enumerate(
        recommended_movies,
        start=1
    ):

        index = movie[0]

        title = movies.iloc[
            index
        ].title

        score = movie[1]

        print(
            f"{i}. {title} "
            f"(Similarity: {score:.3f})"
        )


# -------------------------------------
# Test
# -------------------------------------

recommend(
    "Troy"
)