"""
Evaluation Metrics for Recommendation Systems
===============================================

Metrics Implemented:
--------------------
1. RMSE (Root Mean Square Error)
   RMSE = sqrt(1/n * Σ(r_ui - r̂_ui)²)
   Measures rating prediction accuracy. Lower is better.
   Penalizes large errors more than MAE.

2. MAE (Mean Absolute Error)
   MAE = 1/n * Σ|r_ui - r̂_ui|
   More interpretable than RMSE (same scale as ratings).

3. Precision@K
   P@K = |relevant ∩ recommended_K| / K
   Of the K items recommended, what fraction are relevant?
   Relevant = items with true rating ≥ threshold (e.g., 4.0)

4. Recall@K
   R@K = |relevant ∩ recommended_K| / |relevant|
   Of all truly relevant items, what fraction did we recommend?

5. F1@K
   F1@K = 2 * P@K * R@K / (P@K + R@K)
   Harmonic mean of precision and recall.

6. MAP (Mean Average Precision)
   AP(u) = 1/|relevant_u| * Σ_{k=1}^{K} P@k * rel(k)
   MAP = 1/|U| * Σ_u AP(u)
   Accounts for ranking order — rewards placing relevant items higher.

7. NDCG@K (Normalized Discounted Cumulative Gain)
   DCG@K  = Σ_{k=1}^{K} (2^rel_k - 1) / log2(k+1)
   IDCG@K = DCG of ideal (perfect) ranking
   NDCG@K = DCG@K / IDCG@K
   Graded relevance measure — highly rated items in top positions contribute more.

8. Coverage
   Catalog coverage = |unique recommended items| / |total items|
   Measures how much of the catalog the system explores.

9. Novelty
   Novelty(u) = mean(-log2(popularity(i))) for recommended items i
   Rewards recommending less popular (more novel) items.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Callable
import logging

logger = logging.getLogger(__name__)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Square Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def precision_at_k(
    recommended: List[int],
    relevant: set,
    k: int
) -> float:
    """
    Precision@K: fraction of top-K recommendations that are relevant.
    P@K = |relevant ∩ recommended[:K]| / K
    """
    if k == 0:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(
    recommended: List[int],
    relevant: set,
    k: int
) -> float:
    """
    Recall@K: fraction of relevant items found in top-K recommendations.
    R@K = |relevant ∩ recommended[:K]| / |relevant|
    """
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def f1_at_k(
    recommended: List[int],
    relevant: set,
    k: int
) -> float:
    """F1@K: harmonic mean of Precision@K and Recall@K."""
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def average_precision(
    recommended: List[int],
    relevant: set,
    k: int
) -> float:
    """
    Average Precision for a single user.
    AP = 1/|relevant| * Σ_{k=1}^{K} P@k * rel(k)
    where rel(k) = 1 if item at rank k is relevant, else 0.
    """
    if not relevant:
        return 0.0
    hits = 0
    ap = 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            hits += 1
            ap += hits / (i + 1)  # P@(i+1)
    return ap / min(len(relevant), k)


def ndcg_at_k(
    recommended: List[int],
    relevance: Dict[int, float],
    k: int
) -> float:
    """
    NDCG@K with graded relevance.
    DCG@K  = Σ_{i=1}^{K} (2^rel_i - 1) / log2(i+1)
    NDCG@K = DCG@K / IDCG@K

    Args:
        recommended: Ordered list of recommended item IDs
        relevance: Dict of item_id → relevance score (e.g., rating)
        k: Cutoff
    """
    dcg = 0.0
    for i, item in enumerate(recommended[:k]):
        rel = relevance.get(item, 0.0)
        dcg += (2 ** rel - 1) / np.log2(i + 2)  # log2(rank+1), rank is 1-indexed

    # Ideal DCG — sort by relevance descending
    ideal_rels = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal_rels))

    return dcg / idcg if idcg > 0 else 0.0


class RecommenderEvaluator:
    """
    Evaluates recommendation systems across all users in the test set.

    Usage:
        evaluator = RecommenderEvaluator(k=10, relevance_threshold=4.0)
        metrics = evaluator.evaluate(model, train_df, test_df)
    """

    def __init__(self, k: int = 10, relevance_threshold: float = 4.0):
        """
        Args:
            k: Cutoff for ranking metrics (P@K, R@K, MAP, NDCG@K)
            relevance_threshold: Minimum rating to consider an item "relevant"
        """
        self.k = k
        self.threshold = relevance_threshold

    def evaluate_ratings(
        self,
        predict_fn: Callable[[int, int], float],
        test_df: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Evaluate rating prediction quality (RMSE, MAE).

        Args:
            predict_fn: Callable (user_id, item_id) → predicted_rating
            test_df: DataFrame with user_id, movie_id, rating
        """
        y_true, y_pred = [], []
        for _, row in test_df.iterrows():
            pred = predict_fn(int(row['user_id']), int(row['movie_id']))
            y_true.append(row['rating'])
            y_pred.append(pred)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        return {
            'RMSE': rmse(y_true, y_pred),
            'MAE':  mae(y_true, y_pred),
        }

    def evaluate_ranking(
        self,
        recommend_fn: Callable[[int, int], List[Tuple[int, float]]],
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        n_users: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Evaluate ranking quality (Precision@K, Recall@K, MAP, NDCG@K).

        Args:
            recommend_fn: Callable (user_id, n) → [(item_id, score), ...]
            train_df: Training ratings (to exclude seen items)
            test_df: Test ratings (ground truth)
            n_users: Evaluate on a sample of users (None = all)
        """
        test_users = test_df['user_id'].unique()
        if n_users:
            test_users = np.random.choice(test_users, min(n_users, len(test_users)), replace=False)

        precisions, recalls, f1s, aps, ndcgs = [], [], [], [], []

        for user_id in test_users:
            # Ground truth: items in test set rated above threshold
            user_test = test_df[test_df['user_id'] == user_id]
            relevant = set(
                user_test[user_test['rating'] >= self.threshold]['movie_id'].tolist()
            )
            # Graded relevance (for NDCG)
            relevance = dict(zip(user_test['movie_id'], user_test['rating']))

            if not relevant:
                continue

            # Get recommendations
            recs = recommend_fn(user_id, self.k)
            recommended = [r[0] for r in recs]

            precisions.append(precision_at_k(recommended, relevant, self.k))
            recalls.append(recall_at_k(recommended, relevant, self.k))
            f1s.append(f1_at_k(recommended, relevant, self.k))
            aps.append(average_precision(recommended, relevant, self.k))
            ndcgs.append(ndcg_at_k(recommended, relevance, self.k))

        return {
            f'Precision@{self.k}': np.mean(precisions) if precisions else 0.0,
            f'Recall@{self.k}':    np.mean(recalls)    if recalls    else 0.0,
            f'F1@{self.k}':        np.mean(f1s)        if f1s        else 0.0,
            'MAP':                 np.mean(aps)         if aps        else 0.0,
            f'NDCG@{self.k}':      np.mean(ndcgs)      if ndcgs      else 0.0,
        }

    def coverage(
        self,
        recommend_fn: Callable[[int, int], List[Tuple[int, float]]],
        user_ids: np.ndarray,
        all_item_ids: np.ndarray
    ) -> float:
        """
        Catalog coverage: fraction of all items that appear in at least one recommendation.
        """
        recommended_items = set()
        for user_id in user_ids:
            recs = recommend_fn(user_id, self.k)
            recommended_items.update(r[0] for r in recs)
        return len(recommended_items) / len(all_item_ids)

    def novelty(
        self,
        recommend_fn: Callable[[int, int], List[Tuple[int, float]]],
        user_ids: np.ndarray,
        item_popularity: Dict[int, float]
    ) -> float:
        """
        Novelty: mean self-information of recommended items.
        novelty(i) = -log2(p(i)) where p(i) = popularity of item i
        """
        novelties = []
        for user_id in user_ids:
            recs = recommend_fn(user_id, self.k)
            for item_id, _ in recs:
                pop = item_popularity.get(item_id, 1e-6)
                novelties.append(-np.log2(pop + 1e-10))
        return np.mean(novelties) if novelties else 0.0

    def full_evaluation(
        self,
        model,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        user_item_matrix: pd.DataFrame,
        model_name: str = "Model",
        n_eval_users: int = 200
    ) -> Dict[str, float]:
        """
        Run complete evaluation: RMSE, MAE, P@K, R@K, MAP, NDCG@K.
        """
        logger.info(f"Evaluating {model_name}...")

        # Rating metrics
        rating_metrics = self.evaluate_ratings(model.predict, test_df)

        # Ranking metrics
        def recommend_fn(user_id, n):
            return model.recommend(user_id, n=n)

        ranking_metrics = self.evaluate_ranking(
            recommend_fn, train_df, test_df, n_users=n_eval_users
        )

        metrics = {**rating_metrics, **ranking_metrics}
        logger.info(f"{model_name} results: " +
                    ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        return metrics

    @staticmethod
    def compare_models(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """Create a comparison DataFrame of multiple models."""
        return pd.DataFrame(results).T.round(4)
