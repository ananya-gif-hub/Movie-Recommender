import streamlit as st
from recommender import get_titles, recommend

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("Movie Recommendation System")
st.caption("Explore movies with similar genres using TF-IDF and cosine similarity.")

with st.spinner("Loading movie catalog..."):
    titles = get_titles()

st.write(f"Search the catalog of {len(titles):,} unique titles.")
with st.form("recommendation_form"):
    movie = st.selectbox("Search or choose a movie", titles, index=None,
                         placeholder="Type a movie title...")
    submitted = st.form_submit_button("Recommend")

if submitted:
    if not movie:
        st.warning("Choose a movie first.")
    else:
        results = recommend(movie)
        if results:
            st.subheader("Similar movies")
            for i, title in enumerate(results, 1):
                st.write(f"{i}. {title}")
        else:
            st.info("No genre-based matches found for this movie.")
st.caption("Recommendations are based on genre metadata, not viewing history or streaming availability.")
