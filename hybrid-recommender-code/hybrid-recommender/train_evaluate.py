"""
Main Training & Evaluation Pipeline
=====================================
Run this script to:
1. Load and preprocess MovieLens 100K
2. Train all four models
3. Evaluate each model and the hybrid
4. Generate all visualizations
5. Save model metrics to CSV

Usage:
    python train_evaluate.py [--data-dir data/ml-100k] [--output-dir assets]
                             [--n-factors 50] [--k-neighbors 20]
                             [--eval-users 200] [--sample-user 1]
"""

import os
import sys
import argparse
import json
import pickle
import logging
import numpy as np
import pandas as pd
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.data_preprocessing import MovieLensDataLoader
from src.collaborative_filtering import UserBasedCF, ItemBasedCF
from src.matrix_factorization import SVDRecommender, FunkSVD
from src.content_based import ContentBasedFilter
from src.hybrid_engine import HybridRecommender
from src.evaluation import RecommenderEvaluator
from src.visualizations import generate_all_visualizations, plot_training_curve

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s — %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Train & evaluate hybrid recommender")
    p.add_argument("--data-dir",    default="data/ml-100k")
    p.add_argument("--output-dir",  default="assets")
    p.add_argument("--models-dir",  default="models")
    p.add_argument("--n-factors",   type=int, default=50)
    p.add_argument("--k-neighbors", type=int, default=20)
    p.add_argument("--n-epochs",    type=int, default=20)
    p.add_argument("--eval-users",  type=int, default=200)
    p.add_argument("--sample-user", type=int, default=1)
    p.add_argument("--skip-eval",   action="store_true",
                   help="Skip evaluation (faster, just train + recommend)")
    return p.parse_args()


def print_banner():
    print("\n" + "═" * 60)
    print("   🎬  Hybrid Movie Recommendation System")
    print("   📦  MovieLens 100K  |  4 Models + Ensemble")
    print("═" * 60 + "\n")


def main():
    args = parse_args()
    print_banner()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.models_dir, exist_ok=True)

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    logger.info("Step 1/6: Loading data...")
    loader = MovieLensDataLoader(data_dir=args.data_dir)
    data = loader.load_all()
    user_item_matrix = loader.build_user_item_matrix()
    train_df, test_df = loader.get_train_test_split(test_size=0.2)
    train_matrix = train_df.pivot_table(
        index='user_id', columns='movie_id', values='rating', fill_value=0
    )

    stats = loader.get_statistics()
    print(f"\n  📊 Dataset Statistics:")
    print(f"     Users:      {stats['n_users']:,}")
    print(f"     Movies:     {stats['n_items']:,}")
    print(f"     Ratings:    {stats['n_ratings']:,}")
    print(f"     Sparsity:   {stats['sparsity']:.2%}")
    print(f"     Avg rating: {stats['rating_mean']:.2f} ± {stats['rating_std']:.2f}")
    print()

    # ── 2. Train Models ───────────────────────────────────────────────────────
    logger.info("Step 2/6: Training models...")

    ubcf = UserBasedCF(k_neighbors=args.k_neighbors)
    ubcf.fit(train_matrix)

    ibcf = ItemBasedCF(k_neighbors=args.k_neighbors)
    ibcf.fit(train_matrix)

    svd = SVDRecommender(n_factors=args.n_factors)
    svd.fit(train_matrix)

    funksvd = FunkSVD(n_factors=20, n_epochs=args.n_epochs, lr=0.005, reg=0.02)
    funksvd.fit(train_df)
    plot_training_curve(funksvd.train_losses)

    cbf = ContentBasedFilter()
    cbf.fit(data['movies'])
    for uid in train_df['user_id'].unique():
        cbf.build_user_profile(uid, train_df)

    hybrid = HybridRecommender(n_factors=args.n_factors, k_neighbors=args.k_neighbors)
    hybrid.fit(train_df, data['movies'], train_matrix)

    # ── 3. Save Models ────────────────────────────────────────────────────────
    logger.info("Step 3/6: Saving models...")
    for name, obj in [('ubcf', ubcf), ('ibcf', ibcf), ('svd', svd),
                       ('cbf', cbf), ('hybrid', hybrid)]:
        with open(os.path.join(args.models_dir, f'{name}.pkl'), 'wb') as f:
            pickle.dump(obj, f)

    # Save metadata for the Streamlit app
    meta = {
        'user_ids': sorted(train_df['user_id'].unique().tolist()),
        'movie_ids': sorted(train_df['movie_id'].unique().tolist()),
        'n_users': stats['n_users'],
        'n_items': stats['n_items'],
        'n_ratings': stats['n_ratings'],
        'sparsity': stats['sparsity'],
    }
    with open(os.path.join(args.models_dir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Models saved to {args.models_dir}/")

    # ── 4. Evaluate ───────────────────────────────────────────────────────────
    all_metrics = {}
    if not args.skip_eval:
        logger.info("Step 4/6: Evaluating models...")
        evaluator = RecommenderEvaluator(k=10, relevance_threshold=4.0)

        # Wrapper so SVD can take only (user_id, n) in recommend
        def svd_recommend(user_id, n):
            return svd.recommend(user_id, n=n, user_item_matrix=train_matrix)

        for name, model, rec_fn in [
            ("User-CF",  ubcf,   lambda u, n: ubcf.recommend(u, n=n, exclude_seen=False)),
            ("Item-CF",  ibcf,   lambda u, n: ibcf.recommend(u, n=n, exclude_seen=False)),
            ("SVD",      svd,    svd_recommend),
            ("Hybrid",   hybrid, lambda u, n: [(r['movie_id'], r['predicted_rating'])
                                                for r in hybrid.recommend(u, n=n, exclude_seen=False)]),
        ]:
            rating_m  = evaluator.evaluate_ratings(model.predict, test_df)
            ranking_m = evaluator.evaluate_ranking(rec_fn, train_df, test_df,
                                                   n_users=args.eval_users)
            all_metrics[name] = {**rating_m, **ranking_m}

        cmp = RecommenderEvaluator.compare_models(all_metrics)
        print("\n" + "─" * 60)
        print("  📈 Model Evaluation Results")
        print("─" * 60)
        print(cmp.to_string())
        print("─" * 60 + "\n")
        cmp.to_csv(os.path.join(args.output_dir, "evaluation_results.csv"))
        with open(os.path.join(args.models_dir, 'metrics.json'), 'w') as f:
            json.dump({k: {m: round(v, 5) for m, v in vm.items()}
                       for k, vm in all_metrics.items()}, f, indent=2)
    else:
        logger.info("Step 4/6: Skipping evaluation (--skip-eval)")

    # ── 5. Generate Visualizations ────────────────────────────────────────────
    logger.info("Step 5/6: Generating visualizations...")
    vis_paths = generate_all_visualizations(
        ratings_df=data['ratings'],
        movies_df=data['movies'],
        user_item_matrix=user_item_matrix,
        ubcf_model=ubcf,
        ibcf_model=ibcf,
        svd_model=svd,
        metrics_dict=all_metrics if all_metrics else None,
        sample_user_id=args.sample_user,
        hybrid_model=hybrid,
    )
    print(f"\n  🖼️  Saved {len(vis_paths)} visualizations to {args.output_dir}/")

    # ── 6. Demo Recommendations ───────────────────────────────────────────────
    logger.info("Step 6/6: Demo recommendations...")
    uid = args.sample_user
    recs = hybrid.recommend(uid, n=10)
    print(f"\n  🎬 Top-10 Recommendations for User {uid}:")
    print(f"  {'Rank':<5} {'Title':<38} {'Score':>6}  {'Genres'}")
    print("  " + "─" * 75)
    for rank, r in enumerate(recs, 1):
        print(f"  {rank:<5} {r['title'][:37]:<38} {r['predicted_rating']:>5.2f}  {r.get('genres','')[:25]}")

    explanation = hybrid.explain(uid, recs[0]['movie_id'])
    print(f"\n  💡 {explanation}\n")
    print("═" * 60)
    print("  ✅ Pipeline complete!")
    print(f"  Run the app: streamlit run app.py")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
