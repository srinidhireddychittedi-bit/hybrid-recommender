# GitHub Repository Structure

```
hybrid-recommender/
│
├── 📄 README.md                    # Project overview, quick-start, math, results
├── 📄 requirements.txt             # pip dependencies
├── 📄 setup.py                     # Package installation
├── 📄 conftest.py                  # Pytest root configuration
├── 📄 .gitignore                   # Excludes __pycache__, .pkl models, .zip files
│
├── 🐍 train_evaluate.py            # ★ Main pipeline: train → evaluate → visualize
├── 🌐 app.py                       # ★ Streamlit web application
│
├── 📦 src/                         # Core library
│   ├── __init__.py                 # Public API exports
│   ├── data_preprocessing.py       # MovieLensDataLoader
│   ├── collaborative_filtering.py  # UserBasedCF, ItemBasedCF
│   ├── matrix_factorization.py     # SVDRecommender, FunkSVD
│   ├── content_based.py            # ContentBasedFilter (TF-IDF)
│   ├── hybrid_engine.py            # HybridRecommender (ensemble + cold-start)
│   ├── evaluation.py               # RMSE, MAE, P@K, R@K, MAP, NDCG@K
│   └── visualizations.py           # All matplotlib/seaborn charts
│
├── 🧪 tests/
│   ├── __init__.py
│   └── test_models.py              # 40+ unit tests (metrics, CF, SVD, CBF, Hybrid)
│
├── 📊 data/
│   └── ml-100k/                    # MovieLens 100K (download separately)
│       ├── u.data                  # 100,000 ratings (user_id, movie_id, rating, ts)
│       ├── u.item                  # Movie metadata + genre flags
│       ├── u.user                  # User demographics
│       ├── ua.base                 # Pre-split training set (80k ratings)
│       └── ua.test                 # Pre-split test set (20k ratings)
│
├── 🤖 models/                      # Serialized trained models
│   ├── ubcf.pkl                    # UserBasedCF (gitignored)
│   ├── ibcf.pkl                    # ItemBasedCF (gitignored)
│   ├── svd.pkl                     # SVDRecommender (gitignored)
│   ├── cbf.pkl                     # ContentBasedFilter (gitignored)
│   ├── hybrid.pkl                  # HybridRecommender (gitignored)
│   ├── metadata.json               # User/item IDs, dataset stats
│   └── metrics.json                # Evaluation results per model
│
├── 🖼️ assets/                      # Auto-generated visualizations
│   ├── rating_distribution.png
│   ├── user_item_heatmap.png
│   ├── sparsity_plot.png
│   ├── genre_distribution.png
│   ├── user_similarity_matrix.png
│   ├── item_similarity_matrix.png
│   ├── svd_analysis.png
│   ├── model_comparison.png
│   ├── funksvd_training_curve.png
│   ├── recommendations_user_1.png
│   └── evaluation_results.csv
│
└── 📝 docs/
    ├── project_report.md           # Full technical report
    └── github_structure.md         # This file
```

## Suggested GitHub Topics/Tags

```
recommendation-system  collaborative-filtering  matrix-factorization
svd  content-based-filtering  tfidf  hybrid-model  streamlit
movielens  python  scikit-learn  machine-learning
```

## Commit History (suggested)

```
feat: initial project structure and data loader
feat: implement User-Based and Item-Based Collaborative Filtering
feat: implement SVD and FunkSVD matrix factorization
feat: add TF-IDF content-based filtering
feat: build hybrid ensemble engine with cold-start switching
feat: add evaluation metrics (RMSE, MAP, NDCG@K, P@K, R@K)
feat: add comprehensive visualizations
feat: add Streamlit web application with explainability
test: add 40+ unit tests for all modules
docs: add README, project report, GitHub structure
fix: FunkSVD numpy read-only array bug
refactor: modularize evaluation into RecommenderEvaluator class
perf: precompute user profiles during hybrid fit()
```

## CI/CD (GitHub Actions suggestion)

```yaml
# .github/workflows/test.yml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with: {python-version: '3.11'}
      - run: pip install -r requirements.txt pytest
      - run: pytest tests/ -v
```
