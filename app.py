"""Interactive Streamlit Collaborative Filtering & Genre Movie Recommender (MovieLens 1M)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGES_DIR = ROOT / "images"

st.set_page_config(
    page_title="MovieLens 1M Collaborative Recommender",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource
def load_movielens_and_similarity():
    movies = pd.read_csv(
        DATA_DIR / "movies.dat",
        sep="::",
        engine="python",
        names=["MovieID", "Title", "Genres"],
        encoding="latin-1",
    )
    ratings = pd.read_csv(
        DATA_DIR / "ratings.dat",
        sep="::",
        engine="python",
        names=["UserID", "MovieID", "Rating", "Timestamp"],
        nrows=120000,
    )
    stats = (
        ratings.groupby("MovieID", as_index=False)
        .agg(rating_count=("Rating", "count"), mean_rating=("Rating", "mean"))
        .merge(movies, on="MovieID", how="inner")
    )
    top_movies = stats[stats["rating_count"] >= 25].sort_values("rating_count", ascending=False).head(350)
    piv = (
        ratings[ratings["MovieID"].isin(top_movies["MovieID"])]
        .pivot_table(index="MovieID", columns="UserID", values="Rating", fill_value=0.0)
    )
    sim = cosine_similarity(piv.values)
    sim_df = pd.DataFrame(sim, index=piv.index, columns=piv.index)
    return movies, stats, top_movies, sim_df


movies, stats, top_movies, sim_df = load_movielens_and_similarity()
st.title("MovieLens Collaborative Filtering & Item-Similarity Recommender")
st.caption("Item-Item Cosine Similarity · Matrix Factorization Diagnostics · Real-Time Top-N Recommendations")

k1, k2, k3 = st.columns(3)
k1.metric("Catalog Movies", f"{len(movies):,}")
k2.metric("Popular Indexed Items", f"{len(top_movies):,}")
k3.metric("Mean Rating Across Sample", f"{stats['mean_rating'].mean():.2f} / 5.0")

t1, t2 = st.tabs(["1. Interactive Item Recommender", "2. Embeddings & MF Diagnostics"])
with t1:
    title_to_id = dict(zip(top_movies["Title"], top_movies["MovieID"]))
    chosen_title = st.selectbox("Select a movie you enjoyed:", options=sorted(title_to_id.keys()))
    top_n = st.slider("Number of Recommendations", 5, 20, 10)
    mid = title_to_id[chosen_title]
    sims = sim_df.loc[mid].drop(index=mid).sort_values(ascending=False).head(top_n)
    recs = (
        pd.DataFrame({"MovieID": sims.index, "Cosine_Similarity": sims.values})
        .merge(stats[["MovieID", "Title", "Genres", "rating_count", "mean_rating"]], on="MovieID")
        .round(3)
    )
    st.dataframe(recs[["Title", "Genres", "Cosine_Similarity", "mean_rating", "rating_count"]], use_container_width=True, hide_index=True)

with t2:
    imgs = sorted(IMAGES_DIR.glob("*.png")) if IMAGES_DIR.exists() else []
    for i in range(0, len(imgs), 2):
        cols = st.columns(2)
        for j, p in enumerate(imgs[i : i + 2]):
            cols[j].image(str(p), caption=p.name, use_container_width=True)
