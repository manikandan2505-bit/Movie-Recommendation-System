# 🎬 Movie Recommendation System

A content-based movie recommendation system built using Python, Scikit-learn, Pandas, and Streamlit.

The application recommends movies based on similarities in movie metadata such as genres, keywords, overview, cast, and director. It also includes top-rated movie rankings and interactive dataset analytics.

## 🚀 Features

### 🎯 Movie Recommender

- Select a movie from approximately 4,800 titles
- Get the 5 most similar movie recommendations
- View similarity scores
- View movie ratings
- View release year
- View runtime
- View language
- View movie overview

### ⭐ Top Rated Movies

- IMDb-style weighted rating calculation
- Rankings consider both rating and vote count
- Filter movies by language
- Control the number of displayed movies

### 📊 Dataset Insights

- Total movie count
- Average movie rating
- Average runtime
- Dataset year range
- Movies released by year
- Rating distribution
- Language distribution
- Most popular movies

### ℹ️ Project Methodology

The application includes an About section explaining the complete recommendation pipeline and technologies used.

## 🧠 How the Recommendation System Works

The recommendation pipeline follows these steps:

1. Load the TMDB Movies and Credits datasets
2. Merge movie and credit information
3. Clean and preprocess the data
4. Extract important features:
   - Overview
   - Genres
   - Keywords
   - Top cast members
   - Director
5. Combine features into movie tags
6. Convert tags into numerical vectors using `CountVectorizer`
7. Calculate movie-to-movie similarity using Cosine Similarity
8. Retrieve the 5 most similar movies
9. Display recommendations through a Streamlit application

## 🏗️ Architecture

```text
TMDB Movie Dataset
        ↓
Data Cleaning
        ↓
Feature Extraction
        ↓
Movie Tag Generation
        ↓
CountVectorizer
        ↓
Movie Vectors
        ↓
Cosine Similarity
        ↓
Recommendation Engine
        ↓
Streamlit Web Application
```

## 🌐 Live Application

Try the deployed application here:

**[Launch Movie Recommendation System](https://movie-recommendation-system-mk25.streamlit.app/)**

## 📸 Application Screenshots

### 🎯 Movie Recommender

![Movie Recommender](screenshots/movie_recommender.png)

### ⭐ Top Rated Movies

![Top Rated Movies](screenshots/top_rated_movies.png)

### 📊 Dataset Insights

![Dataset Insights](screenshots/dataset_insights.png)

### ℹ️ About Project

![About Project](screenshots/about_project.png)
