"""
Hybrid Recommendation System — Streamlit Web App
==================================================
Usage:
    streamlit run app.py
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem; font-weight: 800;
        background: linear-gradient(135deg, #4C72B0, #DD8452);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .metric-card {
        background: #f0f4ff; border-radius: 12px;
        padding: 1rem 1.2rem; border-left: 4px solid #4C72B0;
        margin-bottom: 0.5rem;
    }
    .rec-card {
        background: white; border-radius: 10px;
        padding: 0.9rem 1.1rem; margin-bottom: 0.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        border-left: 4px solid #55A868;
    }
    .rec-rank { font-size: 1.3rem; font-weight: 800; color: #4C72B0; }
    .rec-title { font-size: 1.05rem; font-weight: 600; color: #2D3436; }
    .rec-score { font-size: 1.1rem; font-weight: 700; color: #DD8452; }
    .rec-genre { font-size: 0.8rem; color: #636E72; margin-top: 2px; }
    .model-badge {
        display: inline-block; padding: 2px 8px; border-radius: 20px;
        font-size: 0.75rem; font-weight: 600; margin-right: 4px;
    }
    .stTabs [data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ── Load assets ───────────────────────────────────────────────────────────────
MODELS_DIR = "models"
DATA_DIR   = "data/ml-100k"
ASSETS_DIR = "assets"


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    models = {}
    for name in ['ubcf', 'ibcf', 'svd', 'cbf', 'hybrid']:
        path = os.path.join(MODELS_DIR, f'{name}.pkl')
        if os.path.exists(path):
            with open(path, 'rb') as f:
                models[name] = pickle.load(f)
    return models


@st.cache_resource(show_spinner="Loading data…")
def load_data():
    from src.data_preprocessing import MovieLensDataLoader
    loader = MovieLensDataLoader(data_dir=DATA_DIR)
    data   = loader.load_all()
    uim    = loader.build_user_item_matrix()
    return data, uim, loader


@st.cache_data(show_spinner=False)
def load_metadata():
    path = os.path.join(MODELS_DIR, 'metadata.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data(show_spinner=False)
def load_metrics():
    path = os.path.join(MODELS_DIR, 'metrics.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def star_bar(score: float, max_score: float = 5.0) -> str:
    filled = int(round(score / max_score * 5))
    return "★" * filled + "☆" * (5 - filled)


def score_color(score: float) -> str:
    if score >= 4.5: return "#27ae60"
    if score >= 4.0: return "#2ecc71"
    if score >= 3.5: return "#f39c12"
    return "#e74c3c"


# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar(meta):
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/movie-projector.png", width=80)
        st.title("🎬 Movie Recommender")
        st.caption("Hybrid AI • MovieLens 100K")
        st.markdown("---")

        st.markdown("### 🎛️ Configuration")
        user_ids = meta.get('user_ids', list(range(1, 944)))

        user_id = st.number_input(
            "Enter User ID",
            min_value=int(min(user_ids)),
            max_value=int(max(user_ids)),
            value=1, step=1,
            help="User ID from the MovieLens dataset (1–943)"
        )

        n_recs = st.slider("# Recommendations", 5, 20, 10)

        st.markdown("### ⚖️ Model Weights")
        w_ubcf = st.slider("User-CF",    0.0, 1.0, 0.25, 0.05)
        w_ibcf = st.slider("Item-CF",    0.0, 1.0, 0.25, 0.05)
        w_svd  = st.slider("SVD",        0.0, 1.0, 0.35, 0.05)
        w_cbf  = st.slider("Content-CF", 0.0, 1.0, 0.15, 0.05)
        total  = w_ubcf + w_ibcf + w_svd + w_cbf
        if abs(total - 1.0) > 0.01:
            st.warning(f"⚠️ Weights sum to {total:.2f} — will be normalized")
        weights = {'ubcf': w_ubcf, 'ibcf': w_ibcf, 'svd': w_svd, 'cbf': w_cbf}

        exclude_seen = st.checkbox("Exclude already-seen movies", value=True)
        recommend_btn = st.button("🎬 Get Recommendations", type="primary", use_container_width=True)

        st.markdown("---")
        st.markdown("**Dataset Stats**")
        st.markdown(f"👥 {meta.get('n_users', 943):,} users")
        st.markdown(f"🎬 {meta.get('n_items', 1682):,} movies")
        st.markdown(f"⭐ {meta.get('n_ratings', 100000):,} ratings")
        sparsity = meta.get('sparsity', 0.937)
        st.markdown(f"🕳️ {sparsity:.1%} sparse")

        return user_id, n_recs, weights, exclude_seen, recommend_btn


# ── Main Content ──────────────────────────────────────────────────────────────
def render_recommendations(user_id, n_recs, weights, exclude_seen, models, data, uim):
    hybrid = models.get('hybrid')
    if hybrid is None:
        st.error("Hybrid model not found. Run `python train_evaluate.py` first.")
        return

    # Normalize weights
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}

    # Apply weights to the hybrid engine
    hybrid.weights = weights

    with st.spinner(f"Computing recommendations for User {user_id}…"):
        recs = hybrid.recommend(user_id, n=n_recs, exclude_seen=exclude_seen)

    if not recs:
        st.warning(f"No recommendations found for User {user_id}.")
        return

    # ── User profile summary ──────────────────────────────────────────────────
    ratings_df = data['ratings']
    user_history = ratings_df[ratings_df['user_id'] == user_id]
    n_rated = len(user_history)
    avg_rating = user_history['rating'].mean() if n_rated else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("User ID", f"#{user_id}")
    col2.metric("Movies Rated", f"{n_rated:,}")
    col3.metric("Avg Rating Given", f"{avg_rating:.2f} ★" if n_rated else "N/A")
    col4.metric("Cold Start", "Yes ⚠️" if n_rated < 10 else "No ✅")

    st.markdown("---")

    # ── Recommendation cards ──────────────────────────────────────────────────
    st.markdown(f"### 🎬 Top {len(recs)} Recommendations")

    for rank, rec in enumerate(recs, 1):
        score = rec['predicted_rating']
        color = score_color(score)
        stars = star_bar(score)
        genres = rec.get('genres', '')
        title  = rec.get('title', f"Movie {rec['movie_id']}")

        ubcf_c = rec.get('ubcf_score', 0) * weights['ubcf']
        ibcf_c = rec.get('ibcf_score', 0) * weights['ibcf']
        svd_c  = rec.get('svd_score',  0) * weights['svd']
        cbf_c  = rec.get('cbf_score',  0) * weights['cbf']

        st.markdown(f"""
        <div class="rec-card">
          <span class="rec-rank">#{rank}</span>&nbsp;&nbsp;
          <span class="rec-title">{title}</span>&nbsp;&nbsp;
          <span class="rec-score" style="color:{color}">{score:.2f} {stars}</span>
          <div class="rec-genre">🎭 {genres}</div>
          <div style="margin-top:6px;font-size:0.78rem;color:#636E72;">
            User-CF: <b>{ubcf_c:.2f}</b> &nbsp;|&nbsp;
            Item-CF: <b>{ibcf_c:.2f}</b> &nbsp;|&nbsp;
            SVD: <b>{svd_c:.2f}</b> &nbsp;|&nbsp;
            Content: <b>{cbf_c:.2f}</b>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Score breakdown chart ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Score Breakdown")
    from src.visualizations import plot_recommendation_results
    fig_path = plot_recommendation_results(recs, user_id)
    st.image(fig_path, use_container_width=True)

    # ── Explanation ───────────────────────────────────────────────────────────
    if recs:
        with st.expander("💡 Why these recommendations?"):
            for rec in recs[:3]:
                exp = hybrid.explain(user_id, rec['movie_id'])
                st.markdown(f"**{rec['title']}**: {exp}")


def render_analytics(data, uim, models, metrics):
    st.markdown("### 📈 Dataset Analytics")
    tabs = st.tabs(["Rating Distribution", "User-Item Heatmap",
                     "Similarity Matrices", "SVD Analysis",
                     "Model Comparison", "Sparsity"])

    img_map = {
        "rating_dist":   "rating_distribution.png",
        "heatmap":       "user_item_heatmap.png",
        "user_sim":      "user_similarity_matrix.png",
        "item_sim":      "item_similarity_matrix.png",
        "svd":           "svd_analysis.png",
        "model_cmp":     "model_comparison.png",
        "sparsity":      "sparsity_plot.png",
        "training":      "funksvd_training_curve.png",
    }

    def show_img(key):
        path = os.path.join(ASSETS_DIR, img_map[key])
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.info(f"Run `python train_evaluate.py` to generate this chart.")

    with tabs[0]: show_img("rating_dist")
    with tabs[1]: show_img("heatmap")
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.caption("User–User Similarity"); show_img("user_sim")
        with c2:
            st.caption("Item–Item Similarity"); show_img("item_sim")
    with tabs[3]:
        show_img("svd"); show_img("training")
    with tabs[4]:
        show_img("model_cmp")
        if metrics:
            st.dataframe(pd.DataFrame(metrics).T.round(4), use_container_width=True)
    with tabs[5]: show_img("sparsity")


def render_math():
    st.markdown("### 📐 Mathematical Foundations")

    with st.expander("🔵 Cosine Similarity", expanded=False):
        st.markdown("""
**Definition:** Measures the angle between two vectors in high-dimensional space.

$$\\text{sim}(u, v) = \\frac{\\mathbf{u} \\cdot \\mathbf{v}}{\\|\\mathbf{u}\\| \\cdot \\|\\mathbf{v}\\|} = \\frac{\\sum_i u_i v_i}{\\sqrt{\\sum_i u_i^2} \\cdot \\sqrt{\\sum_i v_i^2}}$$

**Range:** −1 (opposite) to +1 (identical), 0 = orthogonal (no correlation)

**In CF:** Each user/item is represented as a vector of ratings. Cosine similarity finds who has the most similar *pattern* of preferences — independent of rating scale.

**Adjusted Cosine (Item-CF):** Subtract the rating user's mean to compensate for users who rate everything high or low:
$$\\text{sim}(i, j) = \\frac{\\sum_u (r_{ui} - \\bar{r}_u)(r_{uj} - \\bar{r}_u)}{\\sqrt{\\sum_u (r_{ui} - \\bar{r}_u)^2} \\cdot \\sqrt{\\sum_u (r_{uj} - \\bar{r}_u)^2}}$$
        """)

    with st.expander("🟣 Matrix Factorization", expanded=False):
        st.markdown("""
**Goal:** Decompose the sparse user-item matrix **R** (m×n) into lower-rank matrices:

$$R \\approx P \\cdot Q^\\top, \\quad P \\in \\mathbb{R}^{m \\times k}, \\quad Q \\in \\mathbb{R}^{n \\times k}$$

Each row **p**_u of **P** is a *user latent vector* (user preferences in k dimensions).  
Each row **q**_i of **Q** is an *item latent vector* (item attributes in k dimensions).

**Prediction:** $\\hat{r}_{ui} = \\mu + b_u + b_i + \\mathbf{p}_u \\cdot \\mathbf{q}_i$

**Objective (FunkSVD):**

$$\\min_{P,Q,b} \\sum_{(u,i) \\in \\mathcal{K}} \\left(r_{ui} - \\hat{r}_{ui}\\right)^2 + \\lambda \\left(\\|\\mathbf{p}_u\\|^2 + \\|\\mathbf{q}_i\\|^2 + b_u^2 + b_i^2\\right)$$

**SGD Update Rules** (error $e_{ui} = r_{ui} - \\hat{r}_{ui}$):

$$\\mathbf{p}_u \\leftarrow \\mathbf{p}_u + \\alpha (e_{ui} \\cdot \\mathbf{q}_i - \\lambda \\mathbf{p}_u)$$
$$\\mathbf{q}_i \\leftarrow \\mathbf{q}_i + \\alpha (e_{ui} \\cdot \\mathbf{p}_u - \\lambda \\mathbf{q}_i)$$
        """)

    with st.expander("🟢 Singular Value Decomposition (SVD)", expanded=False):
        st.markdown("""
**Full SVD** decomposes any matrix **R** exactly:

$$R = U \\Sigma V^\\top$$

- **U** ∈ ℝ^{m×m}: Left singular vectors (user latent space)  
- **Σ** ∈ ℝ^{m×n}: Diagonal matrix of singular values (σ₁ ≥ σ₂ ≥ … ≥ 0)  
- **V** ∈ ℝ^{n×n}: Right singular vectors (item latent space)

**Truncated SVD** (best rank-k approximation by Eckart–Young theorem):

$$R \\approx U_k \\Sigma_k V_k^\\top$$

This minimizes $\\|R - U_k \\Sigma_k V_k^\\top\\|_F$ over all rank-k matrices.

**Explained Variance:** $\\text{EVR}_k = \\sigma_k^2 / \\sum_j \\sigma_j^2$

**Why it works for recommendations:** The latent dimensions capture *hidden factors* — e.g., "action movies", "indie films", "director style" — without requiring explicit labels.
        """)

    with st.expander("🟡 TF-IDF (Content-Based)", expanded=False):
        st.markdown("""
**TF-IDF** weights features by how discriminative they are across the corpus.

$$\\text{TF}(t, d) = \\frac{\\text{count}(t \\in d)}{|d|}$$

$$\\text{IDF}(t, D) = \\log \\frac{|D|}{1 + |\\{d : t \\in d\\}|}$$

$$\\text{TF-IDF}(t, d, D) = \\text{TF}(t,d) \\times \\text{IDF}(t,D)$$

**Intuition:** "Drama" appears in 700/1682 movies → low IDF → low weight.  
"Film-Noir" appears in 24/1682 movies → high IDF → more discriminative.

**User Profile:**
$$\\mathbf{p}_u = \\frac{\\sum_{i \\in \\text{rated}(u)} (r_{ui} - 2.5) \\cdot \\mathbf{v}_i}{\\sum_{i} |r_{ui} - 2.5|}$$

Liked movies (r > 2.5) push the profile toward their features; disliked movies push away.
        """)

    with st.expander("🔴 Hybrid Combination", expanded=False):
        st.markdown("""
**Weighted Hybrid:**

$$\\hat{r}_{ui}^{\\text{hybrid}} = w_1 \\hat{r}_{ui}^{\\text{UBCF}} + w_2 \\hat{r}_{ui}^{\\text{IBCF}} + w_3 \\hat{r}_{ui}^{\\text{SVD}} + w_4 \\hat{r}_{ui}^{\\text{CBF}}$$

with $\\sum_j w_j = 1$.

**Cold-Start Switching:** When $|\\text{rated}(u)| < \\theta$, boost CBF weight:  
- Warm user (≥10 ratings): [UBCF=25%, IBCF=25%, SVD=35%, CBF=15%]  
- Cold user (<10 ratings): [UBCF=10%, IBCF=10%, SVD=10%, CBF=70%]

**Evaluation Metrics:**
| Metric | Formula | Interpretation |
|--------|---------|----------------|
| RMSE | $\\sqrt{\\frac{1}{n}\\sum(r_{ui} - \\hat{r}_{ui})^2}$ | Rating error (lower=better) |
| Precision@K | $\\frac{\\|\\text{rel} \\cap \\text{rec}_K\\|}{K}$ | Of top-K, how many are relevant |
| Recall@K | $\\frac{\\|\\text{rel} \\cap \\text{rec}_K\\|}{\\|\\text{rel}\\|}$ | Of all relevant, how many found |
| MAP | $\\frac{1}{\\|U\\|}\\sum_u \\text{AP}(u)$ | Ranking quality across all users |
| NDCG@K | $\\frac{\\text{DCG@K}}{\\text{IDCG@K}}$ | Graded relevance, order-sensitive |
        """)


def render_about():
    st.markdown("### 🏗️ System Architecture")
    st.markdown("""
```
MovieLens 100K
     │
     ▼
┌─────────────────────────────────────────────────┐
│              Data Preprocessing                  │
│  • Load u.data, u.item, u.user                  │
│  • Build user-item matrix (943 × 1682)          │
│  • Mean-center ratings, train/test split        │
└───────────────────┬─────────────────────────────┘
                    │
     ┌──────────────┼──────────────┐──────────────┐
     ▼              ▼              ▼               ▼
┌─────────┐  ┌─────────┐  ┌────────────┐  ┌────────────┐
│User-CF  │  │Item-CF  │  │SVD / Funk  │  │Content-CBF │
│Cosine   │  │Adj.Cos  │  │Matrix Fact │  │TF-IDF      │
│k=20 NN  │  │k=20 NN  │  │k=50 factors│  │Genre+Title │
└────┬────┘  └────┬────┘  └─────┬──────┘  └─────┬──────┘
     └────────────┴─────────────┴────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │   Hybrid Engine      │
                    │  Weighted Ensemble   │
                    │  Cold-Start Switch   │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   Evaluation Layer   │
                    │  RMSE │ P@K │ MAP   │
                    │  Recall │ NDCG@K    │
                    └─────────────────────┘
```
    """)

    st.markdown("### 🚀 Advanced Interview Topics")
    topics = [
        ("Neural CF (NCF)", "Replace dot product with MLP: NCF(u,i) = MLP([p_u ⊕ q_i])"),
        ("Factorization Machines", "FM captures all pairwise feature interactions in O(kn)"),
        ("Graph Neural Networks", "Model user-item graph: LightGCN propagates embeddings through interaction graph"),
        ("Two-Tower Model", "Separate encoder networks for users and items; trained with contrastive loss"),
        ("Transformer-based (BERT4Rec)", "Self-attention over user's item sequence for sequential recommendations"),
        ("Reinforcement Learning", "RL agent explores recommendation space; reward = long-term user engagement"),
        ("Exploration vs Exploitation", "ε-greedy / UCB / Thompson Sampling to surface novel items"),
        ("Online Learning", "Incremental SGD updates as new ratings arrive — no full retraining needed"),
        ("Debiasing", "Correct for popularity bias, exposure bias, position bias using IPW / causal inference"),
        ("Multi-Objective Ranking", "Optimize for accuracy + diversity + novelty + fairness simultaneously"),
    ]
    for title, desc in topics:
        with st.expander(f"📌 {title}"):
            st.markdown(desc)


# ── App layout ────────────────────────────────────────────────────────────────
def main():
    st.markdown('<div class="main-header">🎬 Hybrid Movie Recommendation System</div>',
                unsafe_allow_html=True)
    st.caption("MovieLens 100K • User-CF + Item-CF + SVD + Content-Based • Hybrid Ensemble")

    meta    = load_metadata()
    models  = load_models()
    metrics = load_metrics()

    if not models:
        st.error("⚠️ No trained models found. Please run:\n```bash\npython train_evaluate.py\n```")
        st.stop()

    data, uim, loader = load_data()

    user_id, n_recs, weights, exclude_seen, recommend_btn = render_sidebar(meta)

    tab_recs, tab_analytics, tab_math, tab_about = st.tabs(
        ["🎬 Recommendations", "📊 Analytics", "📐 Math", "🏗️ About"]
    )

    with tab_recs:
        if recommend_btn:
            render_recommendations(user_id, n_recs, weights, exclude_seen, models, data, uim)
        else:
            st.info("👈 Enter a User ID in the sidebar and click **Get Recommendations**")
            col1, col2 = st.columns(2)
            with col1:
                img = os.path.join(ASSETS_DIR, "user_item_heatmap.png")
                if os.path.exists(img):
                    st.image(img, caption="User-Item Rating Matrix", use_container_width=True)
            with col2:
                img = os.path.join(ASSETS_DIR, "model_comparison.png")
                if os.path.exists(img):
                    st.image(img, caption="Model Performance", use_container_width=True)

    with tab_analytics:
        render_analytics(data, uim, models, metrics)

    with tab_math:
        render_math()

    with tab_about:
        render_about()


if __name__ == "__main__":
    main()
