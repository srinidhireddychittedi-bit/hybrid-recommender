"""
Visualizations for the Hybrid Recommendation System
=====================================================
Generates all charts, heatmaps, and similarity matrices.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from typing import List, Dict, Optional, Tuple
import os
import logging

logger = logging.getLogger(__name__)

# ── Style ─────────────────────────────────────────────────────────────────────
PALETTE = {
    'primary':   '#4C72B0',
    'secondary': '#DD8452',
    'accent':    '#55A868',
    'danger':    '#C44E52',
    'purple':    '#8172B3',
    'bg':        '#F8F9FA',
    'text':      '#2D3436',
}

sns.set_theme(style='whitegrid', font_scale=1.1)
plt.rcParams.update({
    'figure.dpi': 120,
    'savefig.bbox': 'tight',
    'savefig.facecolor': PALETTE['bg'],
    'axes.facecolor': PALETTE['bg'],
    'figure.facecolor': PALETTE['bg'],
})

OUTPUT_DIR = "assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(fig: plt.Figure, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


# ── 1. Rating Distribution ────────────────────────────────────────────────────
def plot_rating_distribution(ratings_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("MovieLens 100K — Rating Distribution", fontsize=15, fontweight='bold')

    # Count plot
    counts = ratings_df['rating'].value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color=PALETTE['primary'], edgecolor='white', width=0.6)
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Rating Frequency")
    for x, y in zip(counts.index, counts.values):
        axes[0].text(x, y + 500, f'{y:,}', ha='center', fontsize=10, color=PALETTE['text'])

    # Ratings per user distribution
    user_counts = ratings_df.groupby('user_id').size()
    axes[1].hist(user_counts, bins=40, color=PALETTE['secondary'], edgecolor='white', alpha=0.85)
    axes[1].axvline(user_counts.mean(), color=PALETTE['danger'], lw=2, ls='--',
                    label=f"Mean={user_counts.mean():.0f}")
    axes[1].set_xlabel("Ratings per User")
    axes[1].set_ylabel("# Users")
    axes[1].set_title("Ratings per User Distribution")
    axes[1].legend()

    plt.tight_layout()
    return _save(fig, "rating_distribution.png")


# ── 2. User-Item Heatmap ─────────────────────────────────────────────────────
def plot_user_item_heatmap(
    user_item_matrix: pd.DataFrame,
    n_users: int = 50,
    n_items: int = 80
) -> str:
    """Plot a subsample of the user-item rating matrix."""
    # Pick most active users and most rated items
    user_activity = (user_item_matrix > 0).sum(axis=1).nlargest(n_users).index
    item_activity = (user_item_matrix > 0).sum(axis=0).nlargest(n_items).index
    sub = user_item_matrix.loc[user_activity, item_activity]

    fig, ax = plt.subplots(figsize=(16, 9))
    cmap = sns.color_palette("YlOrRd", as_cmap=True)
    sub_masked = sub.replace(0, np.nan)
    sns.heatmap(
        sub_masked, ax=ax,
        cmap=cmap, linewidths=0.0,
        xticklabels=False, yticklabels=False,
        cbar_kws={'label': 'Rating (1–5)', 'shrink': 0.6}
    )
    ax.set_title(f"User–Item Rating Heatmap  (top {n_users} users × top {n_items} items)",
                 fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("Movie ID", fontsize=11)
    ax.set_ylabel("User ID", fontsize=11)
    plt.tight_layout()
    return _save(fig, "user_item_heatmap.png")


# ── 3. User Similarity Matrix ─────────────────────────────────────────────────
def plot_user_similarity_matrix(
    similarity_matrix: np.ndarray,
    user_ids: np.ndarray,
    n: int = 40
) -> str:
    """Plot a subsample of the user-user cosine similarity matrix."""
    sub = similarity_matrix[:n, :n]
    sub_ids = user_ids[:n]

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.eye(n, dtype=bool)
    sns.heatmap(
        sub, ax=ax,
        cmap='RdYlGn', center=0,
        mask=mask,
        xticklabels=sub_ids, yticklabels=sub_ids,
        linewidths=0.3, linecolor='white',
        cbar_kws={'label': 'Cosine Similarity', 'shrink': 0.7}
    )
    ax.set_title(f"User–User Cosine Similarity (first {n} users)",
                 fontsize=14, fontweight='bold', pad=12)
    ax.tick_params(labelsize=7)
    plt.tight_layout()
    return _save(fig, "user_similarity_matrix.png")


# ── 4. Item Similarity Matrix ─────────────────────────────────────────────────
def plot_item_similarity_matrix(
    similarity_matrix: np.ndarray,
    item_ids: np.ndarray,
    movies_df: pd.DataFrame,
    n: int = 30
) -> str:
    """Plot item-item adjusted cosine similarity for top-N most rated items."""
    title_map = dict(zip(movies_df['movie_id'], movies_df['title']))
    sub = similarity_matrix[:n, :n]
    labels = [str(title_map.get(item_ids[i], item_ids[i]))[:18] for i in range(n)]

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        sub, ax=ax,
        cmap='Blues', vmin=0, vmax=1,
        xticklabels=labels, yticklabels=labels,
        linewidths=0.3, linecolor='white',
        cbar_kws={'label': 'Adjusted Cosine Similarity', 'shrink': 0.7}
    )
    ax.set_title(f"Item–Item Similarity Matrix (top {n} items)",
                 fontsize=14, fontweight='bold', pad=12)
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.tick_params(axis='y', rotation=0, labelsize=8)
    plt.tight_layout()
    return _save(fig, "item_similarity_matrix.png")


# ── 5. SVD Singular Values ───────────────────────────────────────────────────
def plot_svd_analysis(
    singular_values: np.ndarray,
    explained_variance: np.ndarray
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("SVD Analysis — Latent Factor Structure", fontsize=14, fontweight='bold')

    k = len(singular_values)
    x = np.arange(1, k + 1)

    # Singular values (scree plot)
    axes[0].plot(x, singular_values, 'o-', color=PALETTE['primary'], ms=5, lw=1.8)
    axes[0].fill_between(x, singular_values, alpha=0.15, color=PALETTE['primary'])
    axes[0].set_xlabel("Factor Index")
    axes[0].set_ylabel("Singular Value")
    axes[0].set_title("Scree Plot (Singular Values)")

    # Cumulative explained variance
    cum_var = np.cumsum(explained_variance)
    axes[1].plot(x, cum_var * 100, 's-', color=PALETTE['accent'], ms=5, lw=1.8)
    axes[1].axhline(80, color=PALETTE['danger'], ls='--', lw=1.5, label='80% threshold')
    axes[1].fill_between(x, cum_var * 100, alpha=0.12, color=PALETTE['accent'])
    axes[1].set_xlabel("# Factors")
    axes[1].set_ylabel("Cumulative Explained Variance (%)")
    axes[1].set_title("Explained Variance Ratio")
    axes[1].legend()
    axes[1].set_ylim(0, 105)

    plt.tight_layout()
    return _save(fig, "svd_analysis.png")


# ── 6. Genre Distribution ────────────────────────────────────────────────────
def plot_genre_distribution(movies_df: pd.DataFrame) -> str:
    genres = [
        'Action','Adventure','Animation','Children','Comedy','Crime',
        'Documentary','Drama','Fantasy','Film-Noir','Horror','Musical',
        'Mystery','Romance','Sci-Fi','Thriller','War','Western'
    ]
    genre_counts = {g: movies_df[g].sum() for g in genres if g in movies_df.columns}
    genre_counts = dict(sorted(genre_counts.items(), key=lambda x: x[1], reverse=True))

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(
        list(genre_counts.keys()), list(genre_counts.values()),
        color=plt.cm.tab20.colors[:len(genre_counts)], edgecolor='white'
    )
    ax.set_xlabel("Number of Movies")
    ax.set_title("Genre Distribution in MovieLens 100K", fontsize=14, fontweight='bold')
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 5, bar.get_y() + bar.get_height() / 2,
                f'{int(w)}', va='center', fontsize=9)
    ax.invert_yaxis()
    plt.tight_layout()
    return _save(fig, "genre_distribution.png")


# ── 7. Model Comparison ──────────────────────────────────────────────────────
def plot_model_comparison(metrics_dict: Dict[str, Dict[str, float]]) -> str:
    """Bar chart comparing all models across all metrics."""
    df = pd.DataFrame(metrics_dict).T
    metrics = df.columns.tolist()
    n_metrics = len(metrics)
    n_models = len(df)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    colors = [PALETTE['primary'], PALETTE['secondary'], PALETTE['accent'],
              PALETTE['danger'], PALETTE['purple']]

    for ax, metric in zip(axes, metrics):
        vals = df[metric].values
        bars = ax.bar(df.index, vals,
                      color=colors[:n_models], edgecolor='white', width=0.55)
        ax.set_title(metric, fontweight='bold')
        ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
        ax.tick_params(axis='x', rotation=30, labelsize=9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    fig.suptitle("Model Performance Comparison", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return _save(fig, "model_comparison.png")


# ── 8. Recommendation Results ────────────────────────────────────────────────
def plot_recommendation_results(
    recommendations: List[Dict],
    user_id: int,
    user_history: Optional[List[Dict]] = None
) -> str:
    """Horizontal bar chart of top-N recommendations with model score breakdown."""
    titles = [r['title'][:35] for r in recommendations]
    hybrid  = [r['predicted_rating'] for r in recommendations]
    ubcf    = [r.get('ubcf_score', 0) for r in recommendations]
    ibcf    = [r.get('ibcf_score', 0) for r in recommendations]
    svd_s   = [r.get('svd_score', 0) for r in recommendations]
    cbf_s   = [r.get('cbf_score', 0) for r in recommendations]

    y = np.arange(len(titles))
    fig, ax = plt.subplots(figsize=(13, max(6, len(titles) * 0.65)))

    # Stacked contributions
    w_ubcf = 0.25; w_ibcf = 0.25; w_svd = 0.35; w_cbf = 0.15
    c_ubcf = [s * w_ubcf for s in ubcf]
    c_ibcf = [s * w_ibcf for s in ibcf]
    c_svd  = [s * w_svd  for s in svd_s]
    c_cbf  = [s * w_cbf  for s in cbf_s]

    ax.barh(y, c_ubcf, color=PALETTE['primary'],   label='User-CF (25%)', height=0.6)
    ax.barh(y, c_ibcf, left=c_ubcf, color=PALETTE['secondary'], label='Item-CF (25%)', height=0.6)
    ax.barh(y, c_svd,  left=[a+b for a,b in zip(c_ubcf,c_ibcf)],
            color=PALETTE['accent'],   label='SVD (35%)',      height=0.6)
    ax.barh(y, c_cbf,  left=[a+b+c for a,b,c in zip(c_ubcf,c_ibcf,c_svd)],
            color=PALETTE['purple'],   label='Content-CBF (15%)', height=0.6)

    # Final score label
    for i, score in enumerate(hybrid):
        ax.text(score + 0.03, i, f'{score:.2f}★', va='center', fontsize=10, fontweight='bold')

    ax.set_yticks(y)
    ax.set_yticklabels(titles, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Predicted Rating Score")
    ax.set_xlim(0, 6.2)
    ax.axvline(4.0, color=PALETTE['danger'], ls='--', lw=1.2, alpha=0.6, label='Rating=4.0')
    ax.set_title(f"Top-{len(recommendations)} Hybrid Recommendations  (User {user_id})",
                 fontsize=14, fontweight='bold', pad=12)
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    return _save(fig, f"recommendations_user_{user_id}.png")


# ── 9. FunkSVD Training Curve ────────────────────────────────────────────────
def plot_training_curve(train_losses: List[float]) -> str:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(train_losses) + 1), train_losses,
            'o-', color=PALETTE['primary'], ms=6, lw=2)
    ax.fill_between(range(1, len(train_losses) + 1), train_losses, alpha=0.1,
                    color=PALETTE['primary'])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE")
    ax.set_title("FunkSVD Training Loss Curve", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    return _save(fig, "funksvd_training_curve.png")


# ── 10. Sparsity Visualization ───────────────────────────────────────────────
def plot_sparsity(user_item_matrix: pd.DataFrame, sample_users: int = 100, sample_items: int = 150) -> str:
    sub = (user_item_matrix.iloc[:sample_users, :sample_items] > 0).astype(int)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.spy(sub.values, markersize=1.5, color=PALETTE['primary'])
    sparsity = 1 - user_item_matrix.values.astype(bool).sum() / user_item_matrix.size
    ax.set_title(
        f"Rating Matrix Sparsity  ({sparsity:.1%} sparse)  "
        f"— first {sample_users} users × {sample_items} items",
        fontsize=13, fontweight='bold'
    )
    ax.set_xlabel("Movie ID (index)")
    ax.set_ylabel("User ID (index)")
    plt.tight_layout()
    return _save(fig, "sparsity_plot.png")


# ── Master runner ─────────────────────────────────────────────────────────────
def generate_all_visualizations(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    user_item_matrix: pd.DataFrame,
    ubcf_model=None,
    ibcf_model=None,
    svd_model=None,
    metrics_dict: Optional[Dict] = None,
    sample_user_id: int = 1,
    hybrid_model=None,
) -> Dict[str, str]:
    """Generate and save all standard visualizations. Returns dict of name→path."""
    paths = {}
    logger.info("Generating visualizations...")

    paths['rating_dist']    = plot_rating_distribution(ratings_df)
    paths['heatmap']        = plot_user_item_heatmap(user_item_matrix)
    paths['sparsity']       = plot_sparsity(user_item_matrix)
    paths['genre_dist']     = plot_genre_distribution(movies_df)

    if ubcf_model is not None and ubcf_model.similarity_matrix is not None:
        paths['user_sim'] = plot_user_similarity_matrix(
            ubcf_model.similarity_matrix, ubcf_model.user_ids
        )

    if ibcf_model is not None and ibcf_model.item_similarity is not None:
        paths['item_sim'] = plot_item_similarity_matrix(
            ibcf_model.item_similarity, ibcf_model.item_ids, movies_df
        )

    if svd_model is not None and svd_model.explained_variance_ratio is not None:
        # Reconstruct approximate singular values from factors
        sigma_approx = np.linalg.norm(svd_model.user_factors, axis=0)
        paths['svd'] = plot_svd_analysis(sigma_approx, svd_model.explained_variance_ratio)

    if metrics_dict:
        paths['model_cmp'] = plot_model_comparison(metrics_dict)

    if hybrid_model is not None:
        recs = hybrid_model.recommend(sample_user_id, n=10)
        if recs:
            paths['recs'] = plot_recommendation_results(recs, sample_user_id)

    logger.info(f"Generated {len(paths)} visualizations → {OUTPUT_DIR}/")
    return paths
