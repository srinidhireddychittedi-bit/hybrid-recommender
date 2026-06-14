"""
Hybrid Recommendation Engine
==============================

Combines User-CF, Item-CF, SVD, and Content-Based filtering.

Hybrid Strategies:
------------------
1. Weighted Hybrid:
   score(u,i) = w1*CF_user(u,i) + w2*CF_item(u,i) + w3*SVD(u,i) + w4*CBF(u,i)
   Weights can be fixed, learned via optimization, or dynamically adjusted.

2. Switching Hybrid:
   Use CBF for cold-start users (few ratings), CF for warm users.
   Threshold: switch to CF when user has ≥ N ratings.

3. Cascade Hybrid:
   Stage 1: Use CF to generate candidate pool (e.g., top-50)
   Stage 2: Re-rank using content similarity

4. Feature-Level Hybrid:
   Concatenate latent factors from SVD with content features,
   then apply a ranking model (e.g., logistic regression, LightGBM).

This implementation uses a weighted hybrid with dynamic cold-start switching.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
import logging

from .collaborative_filtering import UserBasedCF, ItemBasedCF
from .matrix_factorization import SVDRecommender, FunkSVD
from .content_based import ContentBasedFilter

logger = logging.getLogger(__name__)


class HybridRecommender:
    """
    Weighted Hybrid Recommendation Engine.

    Combines multiple recommendation strategies:
    - User-Based CF (ubcf)
    - Item-Based CF (ibcf)
    - SVD Matrix Factorization (svd)
    - Content-Based Filtering (cbf)

    For cold-start users (< cold_start_threshold ratings),
    CBF weight is increased automatically.
    """

    DEFAULT_WEIGHTS = {
        'ubcf': 0.25,
        'ibcf': 0.25,
        'svd':  0.35,
        'cbf':  0.15
    }

    COLD_START_WEIGHTS = {
        'ubcf': 0.10,
        'ibcf': 0.10,
        'svd':  0.10,
        'cbf':  0.70
    }

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        cold_start_threshold: int = 10,
        n_factors: int = 50,
        k_neighbors: int = 20
    ):
        """
        Args:
            weights: Dict of model_name → weight (must sum to 1.0)
            cold_start_threshold: # ratings below which CBF gets higher weight
            n_factors: SVD latent dimensions
            k_neighbors: CF neighborhood size
        """
        self.weights = weights or self.DEFAULT_WEIGHTS
        assert abs(sum(self.weights.values()) - 1.0) < 1e-6, "Weights must sum to 1"
        self.cold_start_threshold = cold_start_threshold
        self.n_factors = n_factors
        self.k_neighbors = k_neighbors

        # Sub-models
        self.ubcf = UserBasedCF(k_neighbors=k_neighbors)
        self.ibcf = ItemBasedCF(k_neighbors=k_neighbors)
        self.svd = SVDRecommender(n_factors=n_factors)
        self.cbf = ContentBasedFilter()

        # Data references (set during fit)
        self.user_item_matrix: Optional[pd.DataFrame] = None
        self.ratings_df: Optional[pd.DataFrame] = None
        self.movies_df: Optional[pd.DataFrame] = None
        self.user_rating_counts: Dict[int, int] = {}
        self.all_item_ids: Optional[np.ndarray] = None
        self.is_fitted = False

    def fit(
        self,
        ratings_df: pd.DataFrame,
        movies_df: pd.DataFrame,
        user_item_matrix: pd.DataFrame
    ) -> 'HybridRecommender':
        """
        Fit all sub-models.

        Args:
            ratings_df: Raw ratings (user_id, movie_id, rating, timestamp)
            movies_df: Movie metadata with genre columns
            user_item_matrix: Dense user-item rating matrix (pivot table)
        """
        self.ratings_df = ratings_df
        self.movies_df = movies_df
        self.user_item_matrix = user_item_matrix
        self.all_item_ids = user_item_matrix.columns.values

        # Track rating counts per user
        self.user_rating_counts = ratings_df.groupby('user_id').size().to_dict()

        logger.info("Fitting User-Based CF...")
        self.ubcf.fit(user_item_matrix)

        logger.info("Fitting Item-Based CF...")
        self.ibcf.fit(user_item_matrix)

        logger.info("Fitting SVD...")
        self.svd.fit(user_item_matrix)

        logger.info("Fitting Content-Based Filter...")
        self.cbf.fit(movies_df)

        # Pre-build user profiles for all users
        logger.info("Building content user profiles...")
        for user_id in ratings_df['user_id'].unique():
            self.cbf.build_user_profile(user_id, ratings_df)

        self.is_fitted = True
        logger.info("Hybrid Recommender fully fitted!")
        return self

    def _get_weights(self, user_id: int) -> Dict[str, float]:
        """Get model weights, adjusting for cold-start users."""
        n_ratings = self.user_rating_counts.get(user_id, 0)
        if n_ratings < self.cold_start_threshold:
            logger.debug(f"User {user_id}: cold-start ({n_ratings} ratings) → CBF weights")
            return self.COLD_START_WEIGHTS
        return self.weights

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating via weighted ensemble:
        r̂ = w_ubcf * r̂_ubcf + w_ibcf * r̂_ibcf + w_svd * r̂_svd + w_cbf * r̂_cbf
        """
        weights = self._get_weights(user_id)
        score = 0.0
        score += weights['ubcf'] * self.ubcf.predict(user_id, item_id)
        score += weights['ibcf'] * self.ibcf.predict(user_id, item_id)
        score += weights['svd']  * self.svd.predict(user_id, item_id)
        score += weights['cbf']  * self.cbf.predict(user_id, item_id)
        return float(np.clip(score, 1, 5))

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        return_scores: bool = True
    ) -> List[Dict]:
        """
        Generate top-N hybrid recommendations.

        Returns list of dicts with:
        - movie_id, predicted_rating, individual model scores, title
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit() before recommend()")

        weights = self._get_weights(user_id)

        # Seen items
        seen = set()
        if exclude_seen and self.ratings_df is not None:
            seen = set(
                self.ratings_df[self.ratings_df['user_id'] == user_id]['movie_id'].tolist()
            )

        # Score all candidate items
        candidates = []
        for item_id in self.all_item_ids:
            item_id = int(item_id)
            if item_id in seen:
                continue

            s_ubcf = self.ubcf.predict(user_id, item_id)
            s_ibcf = self.ibcf.predict(user_id, item_id)
            s_svd  = self.svd.predict(user_id, item_id)
            s_cbf  = self.cbf.predict(user_id, item_id)

            hybrid = (
                weights['ubcf'] * s_ubcf +
                weights['ibcf'] * s_ibcf +
                weights['svd']  * s_svd  +
                weights['cbf']  * s_cbf
            )

            candidates.append({
                'movie_id': item_id,
                'predicted_rating': round(float(np.clip(hybrid, 1, 5)), 3),
                'ubcf_score': round(s_ubcf, 3),
                'ibcf_score': round(s_ibcf, 3),
                'svd_score':  round(s_svd, 3),
                'cbf_score':  round(s_cbf, 3),
            })

        # Sort and take top-N
        candidates.sort(key=lambda x: x['predicted_rating'], reverse=True)
        results = candidates[:n]

        # Add movie titles
        if self.movies_df is not None:
            title_map = dict(zip(self.movies_df['movie_id'], self.movies_df['title']))
            genre_map = {}
            for _, row in self.movies_df.iterrows():
                genres = [g for g in [
                    'Action','Adventure','Animation','Children','Comedy','Crime',
                    'Documentary','Drama','Fantasy','Film-Noir','Horror','Musical',
                    'Mystery','Romance','Sci-Fi','Thriller','War','Western'
                ] if row.get(g, 0) == 1]
                genre_map[row['movie_id']] = ', '.join(genres[:3]) if genres else 'Unknown'

            for rec in results:
                rec['title'] = title_map.get(rec['movie_id'], f"Movie {rec['movie_id']}")
                rec['genres'] = genre_map.get(rec['movie_id'], '')

        return results

    def get_model_contributions(
        self,
        user_id: int,
        item_id: int
    ) -> Dict[str, float]:
        """Show how much each model contributed to a prediction."""
        weights = self._get_weights(user_id)
        scores = {
            'ubcf': self.ubcf.predict(user_id, item_id),
            'ibcf': self.ibcf.predict(user_id, item_id),
            'svd':  self.svd.predict(user_id, item_id),
            'cbf':  self.cbf.predict(user_id, item_id),
        }
        contributions = {k: weights[k] * v for k, v in scores.items()}
        contributions['hybrid'] = sum(contributions.values())
        return contributions

    def explain(self, user_id: int, item_id: int) -> str:
        """Generate a human-readable explanation for a recommendation."""
        contrib = self.get_model_contributions(user_id, item_id)
        dominant = max(['ubcf', 'ibcf', 'svd', 'cbf'],
                       key=lambda k: contrib[k])
        reasons = {
            'ubcf': "users with similar tastes also enjoyed this",
            'ibcf': "it's similar to movies you've liked",
            'svd':  "latent preference patterns suggest you'll enjoy it",
            'cbf':  "it matches the content profile of your favorite movies",
        }
        n_ratings = self.user_rating_counts.get(user_id, 0)
        cold = "⚠️ Limited rating history — " if n_ratings < self.cold_start_threshold else ""
        return (
            f"{cold}Predicted rating: {contrib['hybrid']:.2f}/5. "
            f"Primarily recommended because {reasons[dominant]}. "
            f"(UBCF: {contrib['ubcf']:.2f}, IBCF: {contrib['ibcf']:.2f}, "
            f"SVD: {contrib['svd']:.2f}, CBF: {contrib['cbf']:.2f})"
        )
