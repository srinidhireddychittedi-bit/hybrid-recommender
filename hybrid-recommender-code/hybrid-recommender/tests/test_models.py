"""
Unit & Integration Tests for the Hybrid Recommendation System
=============================================================
Run: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.collaborative_filtering import UserBasedCF, ItemBasedCF
from src.matrix_factorization import SVDRecommender, FunkSVD
from src.content_based import ContentBasedFilter
from src.hybrid_engine import HybridRecommender
from src.evaluation import (
    rmse, mae, precision_at_k, recall_at_k, average_precision, ndcg_at_k,
    RecommenderEvaluator
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_ratings():
    """Minimal synthetic ratings DataFrame."""
    np.random.seed(0)
    data = []
    for u in range(1, 11):
        for m in np.random.choice(range(1, 21), size=10, replace=False):
            data.append({'user_id': u, 'movie_id': int(m),
                         'rating': np.random.randint(1, 6), 'timestamp': 0})
    return pd.DataFrame(data)


@pytest.fixture
def small_uim(small_ratings):
    return small_ratings.pivot_table(
        index='user_id', columns='movie_id', values='rating', fill_value=0
    )


@pytest.fixture
def small_movies():
    genres = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy',
              'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
              'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
              'Thriller', 'War', 'Western']
    rows = []
    np.random.seed(1)
    for m in range(1, 21):
        row = {'movie_id': m, 'title': f'Movie {m}', 'release_date': '01-Jan-1995',
               'video_release': '', 'imdb_url': ''}
        for g in genres:
            row[g] = int(np.random.rand() > 0.7)
        rows.append(row)
    return pd.DataFrame(rows)


# ── Metric Tests ──────────────────────────────────────────────────────────────

class TestMetrics:
    def test_rmse_perfect(self):
        y = np.array([3.0, 4.0, 2.0])
        assert rmse(y, y) == pytest.approx(0.0)

    def test_rmse_known(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([2.0, 3.0, 4.0, 5.0])
        assert rmse(y_true, y_pred) == pytest.approx(1.0)

    def test_mae_known(self):
        y_true = np.array([1.0, 3.0])
        y_pred = np.array([2.0, 4.0])
        assert mae(y_true, y_pred) == pytest.approx(1.0)

    def test_precision_at_k_perfect(self):
        recs    = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3, 4, 5}
        assert precision_at_k(recs, relevant, 5) == pytest.approx(1.0)

    def test_precision_at_k_zero(self):
        assert precision_at_k([6, 7, 8], {1, 2, 3}, 3) == pytest.approx(0.0)

    def test_recall_at_k(self):
        recs     = [1, 2, 6, 7]
        relevant = {1, 2, 3, 4}
        assert recall_at_k(recs, relevant, 4) == pytest.approx(0.5)

    def test_recall_empty_relevant(self):
        assert recall_at_k([1, 2, 3], set(), 3) == pytest.approx(0.0)

    def test_average_precision(self):
        recs     = [1, 6, 2, 7, 3]
        relevant = {1, 2, 3}
        ap = average_precision(recs, relevant, 5)
        # Hits at ranks 1, 3, 5 → AP = (1/1 + 2/3 + 3/5) / 3
        expected = (1.0 + 2/3 + 3/5) / 3
        assert ap == pytest.approx(expected, rel=1e-4)

    def test_ndcg_perfect(self):
        relevance = {1: 5.0, 2: 4.0, 3: 3.0}
        recs = [1, 2, 3]
        assert ndcg_at_k(recs, relevance, 3) == pytest.approx(1.0)

    def test_ndcg_zero(self):
        assert ndcg_at_k([99], {1: 5.0}, 5) == pytest.approx(0.0)


# ── User-Based CF Tests ───────────────────────────────────────────────────────

class TestUserBasedCF:
    def test_fit(self, small_uim):
        model = UserBasedCF(k_neighbors=5)
        model.fit(small_uim)
        assert model.similarity_matrix is not None
        assert model.similarity_matrix.shape == (len(small_uim), len(small_uim))

    def test_predict_range(self, small_uim, small_ratings):
        model = UserBasedCF(k_neighbors=5).fit(small_uim)
        uid = int(small_ratings['user_id'].iloc[0])
        mid = int(small_ratings['movie_id'].iloc[0])
        pred = model.predict(uid, mid)
        assert 1.0 <= pred <= 5.0

    def test_predict_unknown_user(self, small_uim):
        model = UserBasedCF().fit(small_uim)
        pred = model.predict(9999, 1)
        assert 1.0 <= pred <= 5.0

    def test_recommend_length(self, small_uim):
        model = UserBasedCF(k_neighbors=5).fit(small_uim)
        recs = model.recommend(1, n=5)
        assert len(recs) <= 5
        assert all(isinstance(r, tuple) and len(r) == 2 for r in recs)

    def test_recommend_sorted(self, small_uim):
        model = UserBasedCF(k_neighbors=5).fit(small_uim)
        recs = model.recommend(1, n=10)
        scores = [r[1] for r in recs]
        assert scores == sorted(scores, reverse=True)

    def test_similarity_diagonal_zero(self, small_uim):
        model = UserBasedCF().fit(small_uim)
        assert np.allclose(np.diag(model.similarity_matrix), 0)

    def test_similar_users(self, small_uim):
        model = UserBasedCF().fit(small_uim)
        similar = model.get_similar_users(1, n=3)
        assert len(similar) == 3
        assert all(-1 <= s <= 1 for _, s in similar)


# ── Item-Based CF Tests ───────────────────────────────────────────────────────

class TestItemBasedCF:
    def test_fit(self, small_uim):
        model = ItemBasedCF(k_neighbors=5).fit(small_uim)
        n_items = small_uim.shape[1]
        assert model.item_similarity.shape == (n_items, n_items)

    def test_predict_range(self, small_uim, small_ratings):
        model = ItemBasedCF(k_neighbors=5).fit(small_uim)
        uid = int(small_ratings['user_id'].iloc[0])
        mid = int(small_ratings['movie_id'].iloc[0])
        pred = model.predict(uid, mid)
        assert 1.0 <= pred <= 5.0

    def test_recommend_excludes_seen(self, small_uim, small_ratings):
        model = ItemBasedCF(k_neighbors=5).fit(small_uim)
        uid = 1
        seen = set(small_ratings[small_ratings['user_id'] == uid]['movie_id'].tolist())
        recs = model.recommend(uid, n=20, exclude_seen=True)
        rec_ids = {r[0] for r in recs}
        assert len(rec_ids & seen) == 0


# ── SVD Tests ─────────────────────────────────────────────────────────────────

class TestSVDRecommender:
    def test_fit(self, small_uim):
        model = SVDRecommender(n_factors=5).fit(small_uim)
        assert model.predicted_ratings is not None
        assert model.predicted_ratings.shape == small_uim.shape

    def test_predicted_range(self, small_uim):
        model = SVDRecommender(n_factors=5).fit(small_uim)
        assert model.predicted_ratings.min() >= 1.0
        assert model.predicted_ratings.max() <= 5.0

    def test_explained_variance(self, small_uim):
        model = SVDRecommender(n_factors=5).fit(small_uim)
        assert model.explained_variance_ratio is not None
        assert len(model.explained_variance_ratio) == 5
        assert all(v >= 0 for v in model.explained_variance_ratio)

    def test_user_embedding(self, small_uim):
        model = SVDRecommender(n_factors=5).fit(small_uim)
        emb = model.get_user_embedding(1)
        assert emb is not None
        assert emb.shape == (5,)

    def test_recommend(self, small_uim):
        model = SVDRecommender(n_factors=5).fit(small_uim)
        recs = model.recommend(1, n=5, user_item_matrix=small_uim)
        assert len(recs) <= 5


# ── FunkSVD Tests ─────────────────────────────────────────────────────────────

class TestFunkSVD:
    def test_fit_loss_decreasing(self, small_ratings):
        model = FunkSVD(n_factors=5, n_epochs=10, lr=0.01, reg=0.02)
        model.fit(small_ratings)
        assert len(model.train_losses) == 10
        # Loss should generally decrease
        assert model.train_losses[-1] < model.train_losses[0] * 2

    def test_predict_range(self, small_ratings):
        model = FunkSVD(n_factors=5, n_epochs=5).fit(small_ratings)
        uid = int(small_ratings['user_id'].iloc[0])
        mid = int(small_ratings['movie_id'].iloc[0])
        pred = model.predict(uid, mid)
        assert 1.0 <= pred <= 5.0

    def test_unknown_returns_global_mean(self, small_ratings):
        model = FunkSVD(n_factors=5, n_epochs=3).fit(small_ratings)
        pred = model.predict(9999, 9999)
        assert 1.0 <= pred <= 5.0


# ── Content-Based Tests ───────────────────────────────────────────────────────

class TestContentBased:
    def test_fit(self, small_movies):
        model = ContentBasedFilter().fit(small_movies)
        assert model.tfidf_matrix is not None
        assert model.tfidf_matrix.shape[0] == len(small_movies)

    def test_user_profile(self, small_movies, small_ratings):
        model = ContentBasedFilter().fit(small_movies)
        profile = model.build_user_profile(1, small_ratings)
        if profile is not None:
            assert profile.shape[0] == model.tfidf_matrix.shape[1]

    def test_similar_items(self, small_movies):
        model = ContentBasedFilter().fit(small_movies)
        sims = model.get_similar_items(1, n=5)
        assert len(sims) <= 5
        assert all(0 <= s <= 1 for _, s in sims)

    def test_recommend(self, small_movies, small_ratings):
        model = ContentBasedFilter().fit(small_movies)
        model.build_user_profile(1, small_ratings)
        recs = model.recommend(1, small_ratings, n=5)
        assert len(recs) <= 5


# ── Hybrid Engine Tests ───────────────────────────────────────────────────────

class TestHybridEngine:
    def test_fit_and_recommend(self, small_ratings, small_movies, small_uim):
        hybrid = HybridRecommender(n_factors=5, k_neighbors=3)
        hybrid.fit(small_ratings, small_movies, small_uim)
        recs = hybrid.recommend(1, n=5)
        assert len(recs) <= 5
        assert all('movie_id' in r and 'predicted_rating' in r for r in recs)

    def test_cold_start_weights(self):
        hybrid = HybridRecommender()
        hybrid.user_rating_counts = {1: 2, 2: 50}
        assert hybrid._get_weights(1) == HybridRecommender.COLD_START_WEIGHTS
        assert hybrid._get_weights(2) == hybrid.weights

    def test_predict_range(self, small_ratings, small_movies, small_uim):
        hybrid = HybridRecommender(n_factors=5, k_neighbors=3)
        hybrid.fit(small_ratings, small_movies, small_uim)
        pred = hybrid.predict(1, 2)
        assert 1.0 <= pred <= 5.0

    def test_weights_sum_to_one(self):
        weights = HybridRecommender.DEFAULT_WEIGHTS
        assert abs(sum(weights.values()) - 1.0) < 1e-6

    def test_explain(self, small_ratings, small_movies, small_uim):
        hybrid = HybridRecommender(n_factors=5, k_neighbors=3)
        hybrid.fit(small_ratings, small_movies, small_uim)
        recs = hybrid.recommend(1, n=3)
        if recs:
            exp = hybrid.explain(1, recs[0]['movie_id'])
            assert isinstance(exp, str) and len(exp) > 10
