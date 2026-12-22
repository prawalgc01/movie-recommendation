import ast
import os
import html

import numpy as np
import pandas as pd
import requests
import streamlit as st
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Cineverse | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -------------------- PAGE STYLE --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

.stApp {
    background: #0b0b0b;
    color: #f5f5f5;
    font-family: 'DM Sans', sans-serif;
}
header[data-testid="stHeader"] { background: rgba(0,0,0,0); }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }

.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

.brand {
    color: #e50914;
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: 2px;
}
.nav-item {
    color: #c8c8c8;
    font-size: 0.92rem;
    padding-top: 0.55rem;
}
.hero {
    background: #181818;
    border: 1px solid #292929;
    border-radius: 14px;
    padding: 42px 38px;
    margin-top: 22px;
    margin-bottom: 28px;
}
.eyebrow {
    color: #e50914;
    text-transform: uppercase;
    letter-spacing: 3px;
    font-size: 0.75rem;
    font-weight: 700;
}
.hero-title {
    color: #ffffff;
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.2rem, 5vw, 4rem);
    line-height: 1.08;
    margin: 12px 0;
}
.hero-copy {
    color: #bdbdbd;
    font-size: 1rem;
    max-width: 600px;
    line-height: 1.7;
}
.section-title {
    color: #ffffff;
    font-size: 1.45rem;
    font-weight: 700;
    margin-top: 1.5rem;
    margin-bottom: 0.2rem;
}
.muted { color: #999999; font-size: 0.88rem; }
.movie-card {
    background: #171717;
    border: 1px solid #292929;
    border-radius: 10px;
    overflow: hidden;
    min-height: 290px;
}
.poster-placeholder {
    height: 245px;
    background: #242424;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 18px;
    color: #f0f0f0;
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
}
.movie-info { padding: 12px 13px 15px 13px; }
.movie-name {
    color: #ffffff;
    font-size: 0.98rem;
    font-weight: 700;
    line-height: 1.3;
}
.movie-meta { color: #a5a5a5; font-size: 0.78rem; margin-top: 6px; }
div[data-testid="stTextInput"] input,
div[data-testid="stSelectbox"] > div > div {
    background: #191919;
    color: white;
    border-color: #383838;
}
.stButton > button {
    background: #e50914;
    color: white;
    border: 0;
    border-radius: 6px;
    font-weight: 700;
    min-height: 42px;
}
.stButton > button:hover {
    background: #b80710;
    color: white;
    border: 0;
}
div[data-testid="stAlert"] { background: #1d1d1d; }
</style>
""", unsafe_allow_html=True)


# -------------------- MODEL --------------------

@st.cache_resource(show_spinner="Preparing your movie recommendation model...")
def load_model():
    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")

    data = movies.merge(credits, on="title")
    data = data.dropna(subset=["overview"]).copy()

    def parse_names(value):
        try:
            return [item["name"] for item in ast.literal_eval(value)]
        except (ValueError, TypeError, SyntaxError):
            return []

    def parse_cast(value):
        return parse_names(value)[:3]

    def parse_director(value):
        try:
            crew_list = ast.literal_eval(value)
            for person in crew_list:
                if person.get("job") == "Director":
                    return [person["name"]]
        except (ValueError, TypeError, SyntaxError):
            pass
        return []

    data["genres"] = data["genres"].apply(parse_names)
    data["keywords"] = data["keywords"].apply(parse_names)
    data["cast"] = data["cast"].apply(parse_cast)
    data["crew"] = data["crew"].apply(parse_director)

    for column in ["genres", "keywords", "cast", "crew"]:
        data[column] = data[column].apply(
            lambda items: [str(item).replace(" ", "").lower() for item in items]
        )

    data["overview_words"] = data["overview"].fillna("").apply(lambda value: value.split())
    data["tags"] = (
        data["overview_words"]
        + data["genres"]
        + data["keywords"]
        + data["cast"]
        + data["crew"]
    )

    model_df = data[[
        "id", "title", "overview", "release_date", "vote_average",
        "runtime", "genres", "tags"
    ]].copy()

    model_df["tags"] = model_df["tags"].apply(lambda words: " ".join(words))

    stemmer = PorterStemmer()

    def stem_text(text):
        return " ".join(stemmer.stem(word) for word in text.split())

    model_df["tags"] = model_df["tags"].apply(stem_text)

    vectorizer = CountVectorizer(max_features=5000, stop_words="english")
    vectors = vectorizer.fit_transform(model_df["tags"])

    return data.reset_index(drop=True), model_df.reset_index(drop=True), vectors


data, model_df, vectors = load_model()


def recommend(movie_title, number=5):
    matches = model_df.index[model_df["title"] == movie_title].tolist()
    if not matches:
        return pd.DataFrame()

    movie_index = matches[0]
    scores = cosine_similarity(vectors[movie_index], vectors).flatten()
    ranked_indices = np.argsort(scores)[::-1]

    results = []
    for index in ranked_indices:
        if index == movie_index:
            continue
        results.append(index)
        if len(results) == number:
            break

    recommendations = model_df.iloc[results].copy()
    recommendations["similarity"] = scores[results]
    return recommendations


# -------------------- OPTIONAL POSTERS --------------------

def get_tmdb_key():
    key = os.getenv("TMDB_API_KEY", "")
    try:
        key = key or st.secrets.get("TMDB_API_KEY", "")
    except Exception:
        pass
    return key


@st.cache_data(show_spinner=False, ttl=86400)
def get_poster(title, year, api_key):
    if not api_key:
        return None

    params = {"api_key": api_key, "query": title}
    if year:
        params["year"] = year

    try:
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params=params,
            timeout=5
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        if results and results[0].get("poster_path"):
            return "https://image.tmdb.org/t/p/w500" + results[0]["poster_path"]
    except requests.RequestException:
        return None
    return None


def movie_year(value):
    if pd.isna(value) or not value:
        return "Year unknown"
    return str(value)[:4]


def movie_card(movie, api_key):
    title = str(movie["title"])
    year = movie_year(movie.get("release_date"))
    poster = get_poster(title, year if year != "Year unknown" else "", api_key)

    with st.container():
        if poster:
            st.image(poster, use_container_width=True)
        else:
            safe_title = html.escape(title)
            st.markdown(
                f'<div class="poster-placeholder">{safe_title}</div>',
                unsafe_allow_html=True
            )

        rating = movie.get("vote_average", 0)
        try:
            rating_text = f"★ {float(rating):.1f}"
        except (ValueError, TypeError):
            rating_text = "Rating unavailable"

        st.markdown(
            f"""
            <div class="movie-info">
                <div class="movie-name">{html.escape(title)}</div>
                <div class="movie-meta">{html.escape(year)} &nbsp; · &nbsp; {rating_text}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# -------------------- HEADER --------------------

top_left, top_right = st.columns([2, 1])
with top_left:
    st.markdown('<div class="brand">CINEVERSE</div>', unsafe_allow_html=True)
with top_right:
    st.markdown(
        '<div class="nav-item" style="text-align:right;">HOME&nbsp;&nbsp;&nbsp;&nbsp; '
        'DISCOVER&nbsp;&nbsp;&nbsp;&nbsp; MY LIST</div>',
        unsafe_allow_html=True
    )

st.markdown("""
<div class="hero">
    <div class="eyebrow">Your personal movie guide</div>
    <div class="hero-title">Find your next<br>favourite movie.</div>
    <div class="hero-copy">
        Pick a movie you love. We'll find films with similar stories,
        genres, cast and themes using your recommendation model.
    </div>
</div>
""", unsafe_allow_html=True)


# -------------------- SEARCH --------------------

st.markdown('<div class="section-title">What are you in the mood for?</div>', unsafe_allow_html=True)
st.markdown('<div class="muted">Search for a movie to discover similar titles.</div>', unsafe_allow_html=True)

movie_titles = sorted(model_df["title"].dropna().unique().tolist())

search_col, button_col = st.columns([4, 1])
with search_col:
    selected_movie = st.selectbox(
        "Choose a movie",
        options=movie_titles,
        index=None,
        placeholder="Start typing a movie title...",
        label_visibility="collapsed"
    )
with button_col:
    find_movies = st.button("Find movies", use_container_width=True)

if find_movies:
    if not selected_movie:
        st.warning("Choose a movie first.")
    else:
        st.session_state["selected_movie"] = selected_movie

if "selected_movie" in st.session_state:
    selected = st.session_state["selected_movie"]
    selected_rows = model_df[model_df["title"] == selected]

    if not selected_rows.empty:
        movie = selected_rows.iloc[0]
        year = movie_year(movie["release_date"])
        rating = movie["vote_average"]
        overview = movie["overview"]

        st.markdown("---")
        st.markdown('<div class="eyebrow">Because you selected</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-title">{html.escape(selected)}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="muted">{html.escape(year)} &nbsp; · &nbsp; ★ {float(rating):.1f}/10</div>',
            unsafe_allow_html=True
        )
        st.write(overview)

        st.markdown('<div class="section-title">More like this</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted">Picked by your content-based recommendation model.</div>', unsafe_allow_html=True)

        results = recommend(selected, 5)
        api_key = get_tmdb_key()

        if results.empty:
            st.info("No recommendations found for this movie.")
        else:
            columns = st.columns(5, gap="medium")
            for column, (_, recommended_movie) in zip(columns, results.iterrows()):
                with column:
                    movie_card(recommended_movie, api_key)

        if not api_key:
            st.caption(
                "Posters are optional. Add a TMDB API key to enable real movie posters; "
                "the recommendation model works without it."
            )

st.markdown("---")
st.markdown(
    '<div class="muted" style="text-align:center;">CINEVERSE · A movie discovery experience powered by your ML model.</div>',
    unsafe_allow_html=True
)
