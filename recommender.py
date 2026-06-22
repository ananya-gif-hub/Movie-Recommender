
import pandas as pd 

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity 

movies=pd.read_csv("movies.csv")

movies["genres"]=movies["genres"].fillna('')

tfidf=TfidfVectorizer()
# TF‑IDF highlights words that are frequent in one doc but rare overall → the most distinctive features.

genre_matrix=tfidf.fit_transform(movies['genres'])

print(genre_matrix)
similarity=cosine_similarity(genre_matrix)
def recommend(movie_name):
    movie_name=movie_name.lower()
    indices = movies[movies['title'].str.lower()==movie_name].index
    if len(indices)==0:
        return["movies not found"]
    

    idx=indices[0]
    print(idx)
    similarity_scores=list(enumerate(similarity[idx]))
    similarity_scores=sorted(similarity_scores,key=lambda x: x[1], reverse=True)

    recommendations=[]
    for movie in similarity_scores[1:6]:
      movie_idx=movie[0]
      recommendations.append(movies.iloc[movie_idx]['title'])
    return recommendations 

