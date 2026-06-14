"""
Collaborative Filtering Module
================================
Implements User-Based and Item-Based Collaborative Filtering.

Mathematics:
-----------
Cosine Similarity:
    sim(u, v) = (u · v) / (||u|| * ||v||)
              = Σ(r_ui * r_vi) / sqrt(Σr_ui²) * sqrt(Σr_vi²)

Pearson Correlation (adjusted cosine for items):
    sim(u, v) = Σ[(r_ui - μ_u)(r_vi - μ_v)] / sqrt[Σ(r_ui - μ_u)² * Σ(r_vi - μ_v)²]

Prediction (User-Based):
    r̂_ui = μ_u + Σ[sim(u,v) * (r_vi - μ_v)] / Σ|sim(u,v)|
    (sum over top-K similar users v who rated item i)

Prediction (Item-Based):
    r̂_ui = Σ[sim(i,j) * r_uj] / Σ|sim(i,j)|
    (sum over top-K similar items j rated by user u)
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class UserBasedCF:
    """
    User-Based Collaborative Filtering.

    Idea: "Users who agreed in the past will agree in the future."
    We find users similar to the target user and use their ratings
    to predict what the target user would rate unseen items.

    Algorithm:
    1. Compute user-user similarity matrix using cosine similarity
    2. For each target (user, item), find top-K most similar users who rated that item
    3. Predict rating as weighted average of their ratings
    4. Recommend items with highest predicted ratings not yet seen by user
    """

    def __init__(self, k_neighbors: int = 20, min_overlap: int = 5):
        """
        Args:
            k_neighbors: Number of nearest neighbors to use for prediction
            min_overlap: Minimum number of co-rated items required
        """
        self.k = k_neighbors
        self.min_overlap = min_overlap
        self.user_item_matrix: Optional[np.ndarray] = None
        self.similarity_matrix: Optional[np.ndarray] = None
        self.user_means: Optional[np.ndarray] = None
        self.user_ids: Optional[np.ndarray] = None
        self.item_ids: Optional[np.ndarray] = None

    def fit(self, user_item_matrix: pd.DataFrame) -> 'UserBasedCF':
        """
        Fit the model by computing user-user similarity matrix.

        Args:
            user_item_matrix: DataFrame with users as rows, items as columns
        """
        self.user_ids = user_item_matrix.index.values
        self.item_ids = user_item_matrix.columns.values
        self.user_item_matrix = user_item_matrix.values.astype(float)

        # Compute user means (only over rated items, i.e., non-zero)
        masked = np.where(self.user_item_matrix > 0, self.user_item_matrix, np.nan)
        self.user_means = np.nanmean(masked, axis=1)
        self.user_means = np.nan_to_num(self.user_means, nan=3.0)

        # Mean-center the matrix (only non-zero entries)
        centered = np.where(
            self.user_item_matrix > 0,
            self.user_item_matrix - self.user_means[:, np.newaxis],
            0
        )

        # Compute cosine similarity on mean-centered matrix (Pearson-equivalent)
        # sim(u,v) = cos(u_centered, v_centered)
        logger.info("Computing user-user similarity matrix...")
        self.similarity_matrix = cosine_similarity(centered)
        np.fill_diagonal(self.similarity_matrix, 0)  # User is not a neighbor of itself

        logger.info(f"User-Based CF fitted: {len(self.user_ids)} users")
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating for a (user, item) pair.

        r̂_ui = μ_u + Σ[sim(u,v) * (r_vi - μ_v)] / Σ|sim(u,v)|
        """
        if user_id not in self.user_ids or item_id not in self.item_ids:
            return 3.0  # fallback to global mean

        u_idx = np.where(self.user_ids == user_id)[0][0]
        i_idx = np.where(self.item_ids == item_id)[0][0]

        # Get similarities with all users
        sims = self.similarity_matrix[u_idx]

        # Filter: only users who rated this item
        item_ratings = self.user_item_matrix[:, i_idx]
        mask = item_ratings > 0
        sims = sims * mask

        # Top-K neighbors
        top_k_idx = np.argsort(np.abs(sims))[-self.k:]
        top_k_sims = sims[top_k_idx]
        top_k_ratings = item_ratings[top_k_idx]
        top_k_means = self.user_means[top_k_idx]

        # Weighted prediction
        numerator = np.sum(top_k_sims * (top_k_ratings - top_k_means))
        denominator = np.sum(np.abs(top_k_sims))

        if denominator < 1e-8:
            return self.user_means[u_idx]

        prediction = self.user_means[u_idx] + numerator / denominator
        return float(np.clip(prediction, 1, 5))

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.

        Returns list of (movie_id, predicted_rating) tuples sorted by score.
        """
        if user_id not in self.user_ids:
            return []

        u_idx = np.where(self.user_ids == user_id)[0][0]
        seen_mask = self.user_item_matrix[u_idx] > 0

        predictions = []
        for i_idx, item_id in enumerate(self.item_ids):
            if exclude_seen and seen_mask[i_idx]:
                continue
            pred = self.predict(user_id, int(item_id))
            predictions.append((int(item_id), pred))

        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]

    def get_similar_users(self, user_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """Return top-N most similar users."""
        if user_id not in self.user_ids:
            return []
        u_idx = np.where(self.user_ids == user_id)[0][0]
        sims = self.similarity_matrix[u_idx]
        top_idx = np.argsort(sims)[-n:][::-1]
        return [(int(self.user_ids[i]), float(sims[i])) for i in top_idx]


class ItemBasedCF:
    """
    Item-Based Collaborative Filtering.

    Idea: "Items that were liked by the same users will be liked by similar users."
    We precompute item-item similarities (more stable over time than user-user).

    Algorithm:
    1. Compute item-item similarity using adjusted cosine similarity
       (normalize by user means, then compute cosine)
    2. For target (user, item), find top-K most similar items that user has rated
    3. Predict as weighted average of those ratings

    Adjusted Cosine Similarity between items i and j:
        sim(i,j) = Σ_u[(r_ui - μ_u)(r_uj - μ_u)] /
                   sqrt[Σ_u(r_ui - μ_u)² * Σ_u(r_uj - μ_u)²]
    """

    def __init__(self, k_neighbors: int = 20):
        self.k = k_neighbors
        self.user_item_matrix: Optional[np.ndarray] = None
        self.item_similarity: Optional[np.ndarray] = None
        self.user_ids: Optional[np.ndarray] = None
        self.item_ids: Optional[np.ndarray] = None
        self.user_means: Optional[np.ndarray] = None

    def fit(self, user_item_matrix: pd.DataFrame) -> 'ItemBasedCF':
        """
        Fit the model by computing item-item adjusted cosine similarity.
        """
        self.user_ids = user_item_matrix.index.values
        self.item_ids = user_item_matrix.columns.values
        self.user_item_matrix = user_item_matrix.values.astype(float)

        # Compute user means
        masked = np.where(self.user_item_matrix > 0, self.user_item_matrix, np.nan)
        self.user_means = np.nanmean(masked, axis=1)
        self.user_means = np.nan_to_num(self.user_means, nan=3.0)

        # Adjusted cosine: subtract user mean from each rating
        adjusted = np.where(
            self.user_item_matrix > 0,
            self.user_item_matrix - self.user_means[:, np.newaxis],
            0
        )

        # Item-item similarity = cosine on columns (items) of adjusted matrix
        logger.info("Computing item-item similarity matrix...")
        self.item_similarity = cosine_similarity(adjusted.T)  # (n_items, n_items)
        np.fill_diagonal(self.item_similarity, 0)

        logger.info(f"Item-Based CF fitted: {len(self.item_ids)} items")
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating: r̂_ui = Σ[sim(i,j)*r_uj] / Σ|sim(i,j)|
        """
        if user_id not in self.user_ids or item_id not in self.item_ids:
            return 3.0

        u_idx = np.where(self.user_ids == user_id)[0][0]
        i_idx = np.where(self.item_ids == item_id)[0][0]

        # Items the user has rated
        user_ratings = self.user_item_matrix[u_idx]
        rated_mask = user_ratings > 0

        # Similarities between target item and all rated items
        item_sims = self.item_similarity[i_idx] * rated_mask

        # Top-K
        top_k_idx = np.argsort(np.abs(item_sims))[-self.k:]
        top_k_sims = item_sims[top_k_idx]
        top_k_ratings = user_ratings[top_k_idx]

        numerator = np.sum(top_k_sims * top_k_ratings)
        denominator = np.sum(np.abs(top_k_sims))

        if denominator < 1e-8:
            return self.user_means[u_idx]

        return float(np.clip(numerator / denominator, 1, 5))

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[Tuple[int, float]]:
        """Generate top-N recommendations."""
        if user_id not in self.user_ids:
            return []

        u_idx = np.where(self.user_ids == user_id)[0][0]
        seen_mask = self.user_item_matrix[u_idx] > 0

        predictions = []
        for i_idx, item_id in enumerate(self.item_ids):
            if exclude_seen and seen_mask[i_idx]:
                continue
            pred = self.predict(user_id, int(item_id))
            predictions.append((int(item_id), pred))

        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]

    def get_similar_items(self, item_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """Return top-N most similar items to a given item."""
        if item_id not in self.item_ids:
            return []
        i_idx = np.where(self.item_ids == item_id)[0][0]
        sims = self.item_similarity[i_idx]
        top_idx = np.argsort(sims)[-n:][::-1]
        return [(int(self.item_ids[i]), float(sims[i])) for i in top_idx]
