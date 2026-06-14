"""
Matrix Factorization via SVD
=============================

Mathematics of SVD-based Collaborative Filtering:
--------------------------------------------------

Full SVD:
    R = U Σ Vᵀ
    R ∈ ℝ^(m×n), U ∈ ℝ^(m×k), Σ ∈ ℝ^(k×k), V ∈ ℝ^(n×k)
    where m = #users, n = #items, k = #latent factors

Truncated SVD (approximation):
    R ≈ Uₖ Σₖ Vₖᵀ
    Minimizes ||R - Uₖ Σₖ Vₖᵀ||_F (Frobenius norm)
    Retains only top-k singular values/vectors

Prediction:
    r̂_ui = (U Σ)_u · V_i^T
          = Σ_f p_uf * q_if      (user latent vector · item latent vector)

FunkSVD (SGD-based, handles missing values):
    Objective: min Σ_{(u,i) observed} (r_ui - p_u · q_i)² + λ(||p_u||² + ||q_i||²)
    
    Gradient updates:
    e_ui = r_ui - p_u · q_i  (error)
    p_u ← p_u + α(e_ui * q_i - λ * p_u)
    q_i ← q_i + α(e_ui * p_u - λ * q_i)
    
    With biases:
    r̂_ui = μ + b_u + b_i + p_u · q_i
    b_u ← b_u + α(e_ui - λ * b_u)
    b_i ← b_i + α(e_ui - λ * b_i)
"""

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.decomposition import TruncatedSVD
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class SVDRecommender:
    """
    Recommendation via Truncated SVD on the user-item matrix.

    Uses scipy's svds to compute the top-k singular value decomposition
    on the mean-centered user-item matrix.
    """

    def __init__(self, n_factors: int = 50):
        """
        Args:
            n_factors: Number of latent factors (singular values to retain)
        """
        self.n_factors = n_factors
        self.user_factors: Optional[np.ndarray] = None   # U * Σ  (m × k)
        self.item_factors: Optional[np.ndarray] = None   # V      (n × k)
        self.predicted_ratings: Optional[np.ndarray] = None
        self.user_ids: Optional[np.ndarray] = None
        self.item_ids: Optional[np.ndarray] = None
        self.user_means: Optional[np.ndarray] = None
        self.explained_variance_ratio: Optional[np.ndarray] = None

    def fit(self, user_item_matrix: pd.DataFrame) -> 'SVDRecommender':
        """
        Fit SVD on mean-centered user-item matrix.

        Steps:
        1. Compute per-user mean μ_u
        2. Center matrix: R_centered[u,i] = R[u,i] - μ_u (only for rated items)
        3. Apply truncated SVD: R_centered ≈ U Σ Vᵀ
        4. Reconstruct full matrix + add back user means
        """
        self.user_ids = user_item_matrix.index.values
        self.item_ids = user_item_matrix.columns.values
        R = user_item_matrix.values.astype(float)

        # Mean-center by user
        masked = np.where(R > 0, R, np.nan)
        self.user_means = np.nanmean(masked, axis=1)
        self.user_means = np.nan_to_num(self.user_means, nan=3.0)

        R_centered = np.where(R > 0, R - self.user_means[:, np.newaxis], 0)

        # Truncated SVD — k must be < min(m,n)
        k = min(self.n_factors, min(R_centered.shape) - 1)
        logger.info(f"Computing truncated SVD with k={k} factors...")

        # svds returns singular values in ascending order — reverse them
        U, sigma, Vt = svds(R_centered, k=k)
        idx = np.argsort(sigma)[::-1]
        U, sigma, Vt = U[:, idx], sigma[idx], Vt[idx, :]

        # Store latent factors
        self.user_factors = U * sigma[np.newaxis, :]   # (m, k): absorb Σ into U
        self.item_factors = Vt.T                        # (n, k)

        # Reconstruct: R̂ = U Σ Vᵀ + μ_u
        R_reconstructed = self.user_factors @ self.item_factors.T
        self.predicted_ratings = R_reconstructed + self.user_means[:, np.newaxis]
        self.predicted_ratings = np.clip(self.predicted_ratings, 1, 5)

        # Explained variance
        total_var = np.sum(R_centered ** 2)
        self.explained_variance_ratio = (sigma ** 2) / (total_var + 1e-10)

        logger.info(f"SVD fitted. Top factor explains {self.explained_variance_ratio[0]:.2%} variance")
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for (user, item) pair."""
        if user_id not in self.user_ids or item_id not in self.item_ids:
            return 3.0
        u_idx = np.where(self.user_ids == user_id)[0][0]
        i_idx = np.where(self.item_ids == item_id)[0][0]
        return float(self.predicted_ratings[u_idx, i_idx])

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        user_item_matrix: Optional[pd.DataFrame] = None
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations using precomputed predicted ratings."""
        if user_id not in self.user_ids:
            return []

        u_idx = np.where(self.user_ids == user_id)[0][0]
        preds = self.predicted_ratings[u_idx].copy()

        if exclude_seen and user_item_matrix is not None:
            seen = user_item_matrix.loc[user_id].values > 0
            preds[seen] = -np.inf

        top_idx = np.argsort(preds)[::-1][:n]
        return [(int(self.item_ids[i]), float(preds[i])) for i in top_idx if preds[i] > -np.inf]

    def get_user_embedding(self, user_id: int) -> Optional[np.ndarray]:
        """Return latent vector for a user (for downstream use)."""
        if user_id not in self.user_ids:
            return None
        u_idx = np.where(self.user_ids == user_id)[0][0]
        return self.user_factors[u_idx]

    def get_item_embedding(self, item_id: int) -> Optional[np.ndarray]:
        """Return latent vector for an item."""
        if item_id not in self.item_ids:
            return None
        i_idx = np.where(self.item_ids == item_id)[0][0]
        return self.item_factors[i_idx]


class FunkSVD:
    """
    FunkSVD — Stochastic Gradient Descent Matrix Factorization.

    Unlike standard SVD, FunkSVD works directly on observed ratings,
    avoiding the need to fill missing values (which introduces bias).

    Model: r̂_ui = μ + b_u + b_i + p_u · q_i

    Parameters:
        n_factors: Dimensionality of latent space
        n_epochs:  Number of SGD passes over training data
        lr:        Learning rate α
        reg:       L2 regularization λ
    """

    def __init__(
        self,
        n_factors: int = 20,
        n_epochs: int = 20,
        lr: float = 0.005,
        reg: float = 0.02
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.P: Optional[np.ndarray] = None   # User factors (m × k)
        self.Q: Optional[np.ndarray] = None   # Item factors (n × k)
        self.b_u: Optional[np.ndarray] = None  # User biases
        self.b_i: Optional[np.ndarray] = None  # Item biases
        self.mu: float = 0.0                    # Global mean
        self.user2idx: dict = {}
        self.item2idx: dict = {}
        self.idx2item: dict = {}
        self.train_losses: List[float] = []

    def fit(self, ratings_df: pd.DataFrame) -> 'FunkSVD':
        """
        Train FunkSVD using SGD on observed ratings.
        """
        users = ratings_df['user_id'].unique()
        items = ratings_df['movie_id'].unique()
        self.user2idx = {u: i for i, u in enumerate(users)}
        self.item2idx = {m: i for i, m in enumerate(items)}
        self.idx2item = {i: m for m, i in self.item2idx.items()}

        m, n = len(users), len(items)
        self.mu = ratings_df['rating'].mean()

        # Initialize factors with small random values
        np.random.seed(42)
        self.P = np.random.normal(0, 0.1, (m, self.n_factors))
        self.Q = np.random.normal(0, 0.1, (n, self.n_factors))
        self.b_u = np.zeros(m)
        self.b_i = np.zeros(n)

        rows = ratings_df[['user_id', 'movie_id', 'rating']].values.copy()
        logger.info(f"Training FunkSVD: {m} users, {n} items, {self.n_factors} factors")

        for epoch in range(self.n_epochs):
            np.random.shuffle(rows)
            epoch_loss = 0.0
            for user_id, item_id, rating in rows:
                u = self.user2idx.get(int(user_id))
                i = self.item2idx.get(int(item_id))
                if u is None or i is None:
                    continue

                # Prediction
                pred = self.mu + self.b_u[u] + self.b_i[i] + self.P[u] @ self.Q[i]
                e = rating - pred
                epoch_loss += e ** 2

                # Update biases
                self.b_u[u] += self.lr * (e - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (e - self.reg * self.b_i[i])

                # Update latent factors (simultaneous update)
                p_u_old = self.P[u].copy()
                self.P[u] += self.lr * (e * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (e * p_u_old - self.reg * self.Q[i])

            rmse = np.sqrt(epoch_loss / len(rows))
            self.train_losses.append(rmse)
            if (epoch + 1) % 5 == 0:
                logger.info(f"  Epoch {epoch+1}/{self.n_epochs} | Train RMSE: {rmse:.4f}")

        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating: μ + b_u + b_i + p_u · q_i"""
        u = self.user2idx.get(user_id)
        i = self.item2idx.get(item_id)
        if u is None or i is None:
            return self.mu
        pred = self.mu + self.b_u[u] + self.b_i[i] + self.P[u] @ self.Q[i]
        return float(np.clip(pred, 1, 5))

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        seen_items: Optional[set] = None
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations."""
        u = self.user2idx.get(user_id)
        if u is None:
            return []
        if seen_items is None:
            seen_items = set()

        preds = []
        for item_id, i in self.item2idx.items():
            if item_id in seen_items:
                continue
            pred = self.mu + self.b_u[u] + self.b_i[i] + self.P[u] @ self.Q[i]
            preds.append((item_id, float(np.clip(pred, 1, 5))))

        preds.sort(key=lambda x: x[1], reverse=True)
        return preds[:n]
