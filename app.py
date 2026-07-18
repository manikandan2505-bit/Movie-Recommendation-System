import streamlit as st
import pickle
import gdown
import pandas as pd
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MOVIES_PATH = (
    BASE_DIR
    / "exports"
    / "movies.pkl"
)

SIMILARITY_PATH = (
    BASE_DIR
    / "exports"
    / "similarity.pkl"
)

METADATA_PATH = (
    BASE_DIR
    / "exports"
    / "movie_metadata.csv"
)

# ==================================================
# DOWNLOAD SIMILARITY MODEL IF MISSING
# ==================================================

GOOGLE_DRIVE_FILE_ID = "1a8m6r-7lvbfozy1uF_Gw15gdriRWTnOi"

def ensure_similarity_file():

    if SIMILARITY_PATH.exists():
        return

    SIMILARITY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with st.spinner(
        "Downloading recommendation model. "
        "This may take a minute on first startup..."
    ):

        try:

            gdown.download(
                id=GOOGLE_DRIVE_FILE_ID,
                output=str(SIMILARITY_PATH),
                quiet=False
            )

        except Exception as error:

            if SIMILARITY_PATH.exists():
                SIMILARITY_PATH.unlink()

            st.error(
                "Failed to download the recommendation model."
            )

            st.exception(error)

            st.stop()

    if (
        not SIMILARITY_PATH.exists()
        or SIMILARITY_PATH.stat().st_size < 100_000_000
    ):

        if SIMILARITY_PATH.exists():
            SIMILARITY_PATH.unlink()

        st.error(
            "The recommendation model download appears "
            "to be incomplete."
        )

        st.stop()


ensure_similarity_file()

# ==================================================
# LOAD DATA
# ==================================================

@st.cache_resource
def load_data():

    with open(
        MOVIES_PATH,
        "rb"
    ) as f:

        movies = pickle.load(f)

    with open(
        SIMILARITY_PATH,
        "rb"
    ) as f:

        similarity = pickle.load(f)

    metadata = pd.read_csv(
        METADATA_PATH
    )

    return (
        movies,
        similarity,
        metadata
    )


movies, similarity, metadata = load_data()

# ==================================================
# RECOMMENDATION FUNCTION
# ==================================================

def recommend(movie_name):

    matching_movies = movies[
        movies["title"] == movie_name
    ]

    if matching_movies.empty:
        return []

    movie_index = (
        matching_movies
        .index[0]
    )

    distances = similarity[
        movie_index
    ]

    movie_list = sorted(
        list(
            enumerate(
                distances
            )
        ),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []

    for movie in movie_list:

        index = movie[0]

        title = (
            movies
            .iloc[index]
            .title
        )

        movie_meta = metadata[
            metadata["title"] == title
        ]

        if movie_meta.empty:
            continue

        movie_meta = (
            movie_meta
            .iloc[0]
        )

        recommendations.append(
            {
                "title":
                    title,

                "rating":
                    movie_meta["rating"],

                "year":
                    movie_meta["release_year"],

                "language":
                    movie_meta["language"],

                "runtime":
                    movie_meta["runtime"],

                "overview":
                    movie_meta["overview"],

                "similarity":
                    round(
                        movie[1] * 100,
                        2
                    )
            }
        )

    return recommendations


# ==================================================
# WEIGHTED RATING FUNCTION
# ==================================================

def calculate_top_movies(data):

    top_movies = data.copy()

    top_movies = top_movies.dropna(
        subset=[
            "rating",
            "vote_count"
        ]
    )

    # C = average rating across all movies
    C = (
        top_movies["rating"]
        .mean()
    )

    # m = minimum votes required
    # 90th percentile means a movie needs more votes
    # than approximately 90% of movies.
    m = (
        top_movies["vote_count"]
        .quantile(0.90)
    )

    qualified = top_movies[
        top_movies["vote_count"] >= m
    ].copy()

    # IMDb-style weighted rating:
    #
    # WR =
    # (v / (v + m)) * R
    # +
    # (m / (v + m)) * C

    qualified["weighted_rating"] = (

        (
            qualified["vote_count"]
            /
            (
                qualified["vote_count"]
                + m
            )
        )
        *
        qualified["rating"]

        +

        (
            m
            /
            (
                qualified["vote_count"]
                + m
            )
        )
        *
        C
    )

    qualified = qualified.sort_values(
        by="weighted_rating",
        ascending=False
    )

    return qualified


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title(
    "🎬 Movie Explorer"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🎯 Movie Recommender",
        "⭐ Top Rated Movies",
        "📊 Dataset Insights",
        "ℹ️ About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Content-Based Movie Recommendation System"
)

# ==================================================
# PAGE 1 — MOVIE RECOMMENDER
# ==================================================

if page == "🎯 Movie Recommender":

    st.title(
        "🎬 Movie Recommendation System"
    )

    st.markdown(
        """
        Find movies similar to your favourite films using
        machine learning and content-based filtering.
        """
    )

    selected_movie = st.selectbox(
        "Choose a movie",
        sorted(
            movies["title"]
            .dropna()
            .unique()
        )
    )

    if st.button(
        "Recommend Movies",
        type="primary"
    ):

        recommendations = recommend(
            selected_movie
        )

        if not recommendations:

            st.warning(
                "No recommendations could be generated."
            )

        else:

            st.subheader(
                f"Movies similar to {selected_movie}"
            )

            for movie in recommendations:

                with st.container():

                    st.subheader(
                        f"🎬 {movie['title']}"
                    )

                    col1, col2, col3, col4 = (
                        st.columns(4)
                    )

                    with col1:

                        if pd.notna(
                            movie["rating"]
                        ):

                            st.metric(
                                "⭐ Rating",
                                round(
                                    movie["rating"],
                                    1
                                )
                            )

                        else:

                            st.metric(
                                "⭐ Rating",
                                "N/A"
                            )

                    with col2:

                        if pd.notna(
                            movie["year"]
                        ):

                            st.metric(
                                "📅 Year",
                                int(
                                    movie["year"]
                                )
                            )

                        else:

                            st.metric(
                                "📅 Year",
                                "N/A"
                            )

                    with col3:

                        if pd.notna(
                            movie["runtime"]
                        ):

                            st.metric(
                                "⏱ Runtime",
                                (
                                    f"{int(movie['runtime'])} min"
                                )
                            )

                        else:

                            st.metric(
                                "⏱ Runtime",
                                "N/A"
                            )

                    with col4:

                        st.metric(
                            "🎯 Similarity",
                            (
                                f"{movie['similarity']}%"
                            )
                        )

                    language = movie[
                        "language"
                    ]

                    if pd.isna(language):
                        language = "Unknown"

                    st.write(
                        f"🌍 Language: {language}"
                    )

                    overview = movie[
                        "overview"
                    ]

                    if pd.isna(overview):

                        st.write(
                            "No overview available."
                        )

                    else:

                        st.write(
                            overview
                        )

                    st.divider()


# ==================================================
# PAGE 2 — TOP RATED MOVIES
# ==================================================

elif page == "⭐ Top Rated Movies":

    st.title(
        "⭐ Top Rated Movies"
    )

    st.markdown(
        """
        Explore highly rated movies ranked using a weighted
        rating system that considers both the movie's rating
        and the number of audience votes.
        """
    )

    top_movies = calculate_top_movies(
        metadata
    )

    # ----------------------------------------------
    # FILTERS
    # ----------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        available_languages = sorted(
            top_movies[
                "language"
            ]
            .dropna()
            .unique()
        )

        language_filter = st.selectbox(
            "Language",
            [
                "All"
            ]
            +
            available_languages
        )

    with col2:

        number_of_movies = st.slider(
            "Number of movies",
            min_value=5,
            max_value=50,
            value=10,
            step=5
        )

    # ----------------------------------------------
    # APPLY LANGUAGE FILTER
    # ----------------------------------------------

    if language_filter != "All":

        top_movies = top_movies[
            top_movies[
                "language"
            ]
            ==
            language_filter
        ]

    top_movies = top_movies.head(
        number_of_movies
    )

    # ----------------------------------------------
    # DISPLAY MOVIES
    # ----------------------------------------------

    if top_movies.empty:

        st.warning(
            "No movies found for this filter."
        )

    else:

        for rank, (_, movie) in enumerate(
            top_movies.iterrows(),
            start=1
        ):

            with st.container():

                st.subheader(
                    f"#{rank} — {movie['title']}"
                )

                col1, col2, col3, col4 = (
                    st.columns(4)
                )

                with col1:

                    st.metric(
                        "⭐ Rating",
                        round(
                            movie["rating"],
                            1
                        )
                    )

                with col2:

                    if pd.notna(
                        movie["release_year"]
                    ):

                        st.metric(
                            "📅 Year",
                            int(
                                movie[
                                    "release_year"
                                ]
                            )
                        )

                    else:

                        st.metric(
                            "📅 Year",
                            "N/A"
                        )

                with col3:

                    st.metric(
                        "🗳 Votes",
                        f"{int(movie['vote_count']):,}"
                    )

                with col4:

                    st.metric(
                        "🏆 Weighted Score",
                        round(
                            movie[
                                "weighted_rating"
                            ],
                            2
                        )
                    )

                if pd.notna(
                    movie["runtime"]
                ):

                    st.write(
                        "⏱ Runtime:",
                        f"{int(movie['runtime'])} minutes"
                    )

                overview = movie[
                    "overview"
                ]

                if pd.notna(overview):

                    st.write(
                        overview
                    )

                st.divider()
# ==================================================
# PAGE 3 — DATASET INSIGHTS
# ==================================================

elif page == "📊 Dataset Insights":

    st.title(
        "📊 Movie Dataset Insights"
    )

    st.markdown(
        """
        Explore key statistics and trends from the movie
        dataset used by the recommendation system.
        """
    )

    # ----------------------------------------------
    # DATASET METRICS
    # ----------------------------------------------

    total_movies = len(metadata)

    average_rating = (
        metadata["rating"]
        .mean()
    )

    average_runtime = (
        metadata["runtime"]
        .mean()
    )

    valid_years = (
        metadata["release_year"]
        .dropna()
    )

    earliest_year = int(
        valid_years.min()
    )

    latest_year = int(
        valid_years.max()
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "🎬 Total Movies",
            f"{total_movies:,}"
        )

    with col2:

        st.metric(
            "⭐ Average Rating",
            round(
                average_rating,
                2
            )
        )

    with col3:

        st.metric(
            "⏱ Average Runtime",
            f"{round(average_runtime)} min"
        )

    with col4:

        st.metric(
            "📅 Year Range",
            f"{earliest_year}–{latest_year}"
        )

    st.divider()

    # ----------------------------------------------
    # MOVIES RELEASED BY YEAR
    # ----------------------------------------------

    st.subheader(
        "📈 Movies Released by Year"
    )

    yearly_movies = (
        metadata
        .dropna(
            subset=["release_year"]
        )
        .groupby(
            "release_year"
        )
        .size()
        .reset_index(
            name="movies"
        )
    )

    yearly_movies["release_year"] = (
        yearly_movies[
            "release_year"
        ]
        .astype(int)
    )

    yearly_movies = (
        yearly_movies
        .set_index(
            "release_year"
        )
    )

    st.line_chart(
        yearly_movies
    )

    st.divider()

    # ----------------------------------------------
    # RATING DISTRIBUTION
    # ----------------------------------------------

    st.subheader(
        "⭐ Rating Distribution"
    )

    rating_data = (
        metadata[
            ["rating"]
        ]
        .dropna()
    )

    st.bar_chart(
        rating_data["rating"]
        .round()
        .value_counts()
        .sort_index()
    )

    st.divider()

    # ----------------------------------------------
    # LANGUAGE DISTRIBUTION
    # ----------------------------------------------

    st.subheader(
        "🌍 Most Common Movie Languages"
    )

    language_counts = (
        metadata[
            "language"
        ]
        .dropna()
        .value_counts()
        .head(10)
    )

    st.bar_chart(
        language_counts
    )

    st.divider()

    # ----------------------------------------------
    # MOST POPULAR MOVIES
    # ----------------------------------------------

    st.subheader(
        "🔥 Most Popular Movies"
    )

    popular_movies = (
        metadata
        .dropna(
            subset=["popularity"]
        )
        .sort_values(
            by="popularity",
            ascending=False
        )
        .head(10)
    )

    for rank, (_, movie) in enumerate(
        popular_movies.iterrows(),
        start=1
    ):

        col1, col2, col3 = st.columns(
            [4, 1, 1]
        )

        with col1:

            st.write(
                f"**#{rank} — {movie['title']}**"
            )

        with col2:

            st.write(
                f"⭐ {movie['rating']:.1f}"
            )

        with col3:

            if pd.notna(
                movie["release_year"]
            ):

                st.write(
                    f"📅 {int(movie['release_year'])}"
                )

        st.progress(
            min(
                float(
                    movie["popularity"]
                )
                /
                float(
                    popular_movies[
                        "popularity"
                    ]
                    .max()
                ),
                1.0
            )
        )
# ==================================================
# PAGE 4 — ABOUT PROJECT
# ==================================================

elif page == "ℹ️ About Project":

    st.title("ℹ️ About This Project")

    st.markdown("""
### 🎬 Movie Recommendation System

This project is a **content-based movie recommendation system**
built using machine learning and the TMDB 5000 Movies dataset.

It recommends movies based on similarities in their content and
metadata rather than relying on user ratings or viewing history.

---

### 🧠 How the Recommendation Engine Works

The recommendation pipeline follows these steps:

1. **Data Collection**
   - TMDB 5000 Movies dataset
   - TMDB 5000 Credits dataset

2. **Data Preprocessing**
   - Movies and credits datasets are merged.
   - Missing and duplicate values are handled.

3. **Feature Engineering**
   Important movie characteristics are extracted:

   - Overview
   - Genres
   - Keywords
   - Top cast members
   - Director

4. **Tag Generation**

   These features are combined into a single textual representation
   called **tags**.

5. **Vectorization**

   `CountVectorizer` converts movie tags into numerical vectors that
   machine-learning algorithms can compare.

6. **Similarity Calculation**

   **Cosine Similarity** measures how similar every movie is to every
   other movie.

7. **Recommendation**

   When a movie is selected, the system retrieves the movies with the
   highest similarity scores.

---

### 🎯 Recommendation Architecture

Movie Dataset

↓

Data Cleaning & Feature Engineering

↓

Movie Tags

↓

CountVectorizer

↓

Movie Vectors

↓

Cosine Similarity Matrix

↓

Top Similar Movies

↓

Streamlit Application

---

### ⭐ Top Rated Movies

The Top Rated section uses a **weighted rating formula** instead of
simply sorting movies by their average rating.

This prevents movies with very few votes from unfairly ranking above
movies with large numbers of audience votes.

The formula considers:

- Average movie rating
- Number of votes
- Dataset-wide average rating
- Minimum vote threshold

---

### 📊 Dataset Analytics

The application also provides exploratory analytics including:

- Total number of movies
- Average rating
- Average runtime
- Release-year trends
- Rating distribution
- Language distribution
- Most popular movies

---

### 🛠 Technologies Used

- Python
- Pandas
- Scikit-learn
- CountVectorizer
- Cosine Similarity
- Streamlit
- Pickle

---

### 📂 Dataset

The project uses the **TMDB 5000 Movie Dataset** containing
approximately 4,800 movies.

The recommendation results and analytics therefore reflect the
movies contained in this dataset rather than a live catalogue of
all currently available films.

---

### 💡 Recommendation Type

This system uses:

**Content-Based Filtering**

It does not currently use:

- User viewing history
- Collaborative filtering
- Personal user profiles
- Live streaming-platform data

These could be implemented as future enhancements.
""")