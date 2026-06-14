"""
Content-Based Filtering using TF-IDF
======================================

Mathematics:
-----------
TF-IDF (Term Frequency - Inverse Document Frequency):
    TF(t, d)  = count(t in d) / len(d)         (normalized term frequency)
    IDF(t, D) = log(|D| / (1 + |{d: t∈d}|))    (inverse document frequency)
    TF-IDF(t, d, D) = TF(t, d) × IDF(t, D)

For movie genre vectors:
    Each movie is a binary vector of genres.
    TF-IDF weights rare genres more (since common genres like Drama appear in many movies).

Cosine Similarity between movies i and j:
    sim(i, j) = (v_i · v_j) / (||v_i|| * ||v_j||)

User Profile:
    The user profile is a weighted average of item vectors, weighted by ratings:
    profile_u = Σ_{i ∈ rated(u)} r_ui * v_i / Σ_{i ∈ rated(u)} r_ui

Prediction:
    score(u, i) = profile_u · v_i / (||profile_u|| * ||v_i||)
                = cosine_similarity(profile_u, v_i)
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from typing import List, Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)

GENRES = [
    'Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime',
    'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical',
    'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
]


class ContentBasedFilter:
    """
    Content-Based Filtering using TF-IDF on movie genre features.

    Strategy:
    1. Build a "document" for each movie from its genres (+ title tokens)
    2. Compute TF-IDF vectors for all movies
    3. Build user profiles from their rating history
    4. Recommend movies most similar to the user profile
    """

    def __init__(self):
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.item_similarity: Optional[np.ndarray] = None
        self.movie_ids: Optional[np.ndarray] = None
        self.item_id_to_idx: Dict[int, int] = {}
        self.user_profiles: Dict[int, np.ndarray] = {}
        self.tfidf: Optional[TfidfVectorizer] = None

    def _build_movie_document(self, row: pd.Series) -> str:
        """
        Convert a movie row to a text "document".
        Genres present are repeated to amplify their weight.
        Title tokens are included for richer content.
        """
        genre_terms = []
        for genre in GENRES:
            if row.get(genre, 0) == 1:
                # Repeat genre 3x to boost its TF weight
                genre_terms.extend([genre.lower().replace('-', '_')] * 3)

        # Add title tokens (strip year)
        title = str(row.get('title', ''))
        title_tokens = title.lower().replace('(', '').replace(')', '').split()
        title_tokens = [t for t in title_tokens if len(t) > 2 and not t.isdigit()]

        return ' '.join(genre_terms + title_tokens)

    def fit(self, movies_df: pd.DataFrame) -> 'ContentBasedFilter':
        """
        Fit the TF-IDF model on the movie corpus.

        Args:
            movies_df: DataFrame with movie_id, title, genre binary columns
        """
        self.movie_ids = movies_df['movie_id'].values
        self.item_id_to_idx = {mid: idx for idx, mid in enumerate(self.movie_ids)}

        # Build text corpus
        corpus = movies_df.apply(self._build_movie_document, axis=1).tolist()

        # TF-IDF vectorization
        # sublinear_tf=True applies log(1+tf) to dampen high-frequency terms
        self.tfidf = TfidfVectorizer(
            sublinear_tf=True,
            min_df=1,
            analyzer='word',
            token_pattern=r'\w+'
        )
        self.tfidf_matrix = self.tfidf.fit_transform(corpus).toarray()

        logger.info(
            f"TF-IDF matrix: {self.tfidf_matrix.shape}, "
            f"vocabulary size: {len(self.tfidf.vocabulary_)}"
        )

        # Precompute item-item cosine similarity
        logger.info("Computing item-item content similarity...")
        self.item_similarity = cosine_similarity(self.tfidf_matrix)
        np.fill_diagonal(self.item_similarity, 0)

        return self

    def build_user_profile(
        self,
        user_id: int,
        ratings_df: pd.DataFrame,
        min_rating: float = 4.0
    ) -> Optional[np.ndarray]:
        """
        Build a user's content profile from their rating history.

        The profile is a weighted sum of liked-item TF-IDF vectors:
        profile_u = Σ_{i: r_ui >= min_rating} (r_ui - 2.5) * v_i

        We use (rating - 2.5) so disliked items (r<2.5) subtract from profile.
        """
        user_ratings = ratings_df[ratings_df['user_id'] == user_id]
        if user_ratings.empty:
            return None

        profile = np.zeros(self.tfidf_matrix.shape[1])
        total_weight = 0.0

        for _, row in user_ratings.iterrows():
            item_id = int(row['movie_id'])
            rating = float(row['rating'])
            if item_id not in self.item_id_to_idx:
                continue
            idx = self.item_id_to_idx[item_id]
            weight = rating - 2.5  # positive for liked, negative for disliked
            profile += weight * self.tfidf_matrix[idx]
            total_weight += abs(weight)

        if total_weight < 1e-8:
            return None

        profile /= total_weight
        # Normalize to unit vector for cosine comparison
        norm = np.linalg.norm(profile)
        if norm > 1e-8:
            profile /= norm

        self.user_profiles[user_id] = profile
        return profile

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict interest score (0-1) for (user, item).
        Returns cosine similarity between user profile and item vector.
        Maps [0, 1] → [1, 5] for compatibility with other models.
        """
        if item_id not in self.item_id_to_idx:
            return 3.0

        profile = self.user_profiles.get(user_id)
        if profile is None:
            return 3.0

        i_idx = self.item_id_to_idx[item_id]
        item_vec = self.tfidf_matrix[i_idx]
        sim = float(np.dot(profile, item_vec))  # profile is already normalized

        # Map similarity [-1,1] → [1,5]
        return float(np.clip(1 + (sim + 1) * 2, 1, 5))

    def recommend(
        self,
        user_id: int,
        ratings_df: pd.DataFrame,
        n: int = 10,
        exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Generate top-N content-based recommendations.
        """
        # Build user profile if not cached
        if user_id not in self.user_profiles:
            profile = self.build_user_profile(user_id, ratings_df)
            if profile is None:
                return []
        else:
            profile = self.user_profiles[user_id]

        # Items the user has seen
        seen = set()
        if exclude_seen:
            seen = set(ratings_df[ratings_df['user_id'] == user_id]['movie_id'].tolist())

        # Score all items
        scores = self.tfidf_matrix @ profile  # cosine similarity (profile is normalized)
        preds = []
        for i_idx, score in enumerate(scores):
            item_id = int(self.movie_ids[i_idx])
            if item_id in seen:
                continue
            # Map to [1, 5] scale
            mapped = float(np.clip(1 + (score + 1) * 2, 1, 5))
            preds.append((item_id, mapped))

        preds.sort(key=lambda x: x[1], reverse=True)
        return preds[:n]

    def get_similar_items(self, item_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """Return top-N content-similar movies."""
        if item_id not in self.item_id_to_idx:
            return []
        i_idx = self.item_id_to_idx[item_id]
        sims = self.item_similarity[i_idx]
        top_idx = np.argsort(sims)[-n:][::-1]
        return [(int(self.movie_ids[i]), float(sims[i])) for i in top_idx]

    def get_item_vector(self, item_id: int) -> Optional[np.ndarray]:
        """Return TF-IDF vector for an item."""
        if item_id not in self.item_id_to_idx:
            return None
        return self.tfidf_matrix[self.item_id_to_idx[item_id]]
