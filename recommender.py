"""Genre-based movie recommendations using TF-IDF and cosine similarity."""
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).with_name("movies copy.csv")


def genre_tokens(value):
    return [genre.strip() for genre in value.split("|")
            if genre.strip() and genre.strip() != "(no genres listed)"]


def normalize(title):
    return " ".join(title.casefold().split())


@lru_cache(maxsize=1)
def load_catalog():
    movies = pd.read_csv(DATA_PATH, usecols=["title", "genres"]).dropna(subset=["title"])
    movies = movies.reset_index(drop=True)
    movies["title"] = movies["title"].astype(str)
    movies["genres"] = movies["genres"].fillna("").astype(str)
    vectorizer = TfidfVectorizer(tokenizer=genre_tokens, token_pattern=None)
    matrix = vectorizer.fit_transform(movies["genres"])
    return movies, matrix


def get_titles():
    movies, _ = load_catalog()
    return sorted(movies["title"].unique().tolist(), key=str.casefold)


def recommend(movie_name, limit=5):
    movies, matrix = load_catalog()
    query = normalize(movie_name)
    matches = movies.index[movies["title"].map(normalize) == query]
    if not len(matches) or limit <= 0:
        return []

    idx = matches[0]
    # Compute one similarity row rather than allocating a dense N x N matrix.
    scores = cosine_similarity(matrix[idx], matrix).ravel()
    ranked = sorted(range(len(movies)), key=lambda i: (-scores[i], i))
    seen = {query}
    recommendations = []
    for i in ranked:
        if i == idx or scores[i] <= 0:
            continue
        title = movies.iloc[i]["title"]
        if normalize(title) in seen:
            continue
        seen.add(normalize(title))
        recommendations.append(title)
        if len(recommendations) >= limit:
            break
    return recommendations
