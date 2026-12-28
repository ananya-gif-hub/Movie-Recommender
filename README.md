# Movie Recommender

A content-based movie recommendation system using TF-IDF vectorization and cosine similarity over genres from the repository's existing movie catalog.

## Live demo

[Try the live Movie Recommender](https://ananya-movie-recommender.streamlit.app/)

The deployed catalog contains 9,737 unique movie titles.

## Features

- Search and select a movie from the catalog.
- Return up to five unique movies with similar genres, excluding the selected title.
- Compute similarity for the selected movie on demand, avoiding a full dense similarity matrix.
- No external AI service, database, account, or API key required.

The catalog uses `movies copy.csv`. The existing ratings CSV remains in the repository but is not used in this genre-based algorithm. Recommendations do not reflect ratings, viewing history or current streaming availability.

## Deployment tools

| Tool | Role |
| --- | --- |
| GitHub | Source code hosting and version control |
| Streamlit Community Cloud | Public app hosting and deployment |
| Streamlit | Interactive Python web application |
| pip / requirements.txt | Python dependency installation |
| pandas | Reading the CSV catalog |
| scikit-learn | TF-IDF and cosine similarity |

## Run locally

```sh
pip install -r requirements.txt
streamlit run app2.py
```

Run logic tests with `python -m unittest test_recommender`.

## Deploy

In Streamlit Community Cloud, choose the repository, branch `main`, and main file `app2.py`. No secrets are needed.
