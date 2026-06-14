"""
Data Preprocessing Module for MovieLens 100K
=============================================
Handles loading, cleaning, and transforming the MovieLens dataset.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Optional
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GENRES = [
    'Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime',
    'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical',
    'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
]


class MovieLensDataLoader:
    """
    Loads and preprocesses the MovieLens 100K dataset.

    The MovieLens 100K dataset contains:
    - 100,000 ratings (1-5) from 943 users on 1,682 movies
    - Each user has rated at least 20 movies
    - Simple demographic info for the users (age, gender, occupation, zip)
    """

    def __init__(self, data_dir: str = "data/ml-100k"):
        self.data_dir = data_dir
        self.ratings_df: Optional[pd.DataFrame] = None
        self.movies_df: Optional[pd.DataFrame] = None
        self.users_df: Optional[pd.DataFrame] = None
        self.user_item_matrix: Optional[pd.DataFrame] = None
        self.n_users: int = 0
        self.n_items: int = 0

    def load_ratings(self) -> pd.DataFrame:
        """Load the u.data file containing all ratings."""
        path = os.path.join(self.data_dir, "u.data")
        self.ratings_df = pd.read_csv(
            path, sep='\t', header=None,
            names=['user_id', 'movie_id', 'rating', 'timestamp'],
            engine='python'
        )
        logger.info(f"Loaded {len(self.ratings_df):,} ratings")
        return self.ratings_df

    def load_movies(self) -> pd.DataFrame:
        """Load movie metadata including genre flags."""
        path = os.path.join(self.data_dir, "u.item")
        cols = ['movie_id', 'title', 'release_date', 'video_release', 'imdb_url'] + GENRES
        self.movies_df = pd.read_csv(
            path, sep='|', header=None, names=cols,
            encoding='latin-1', engine='python'
        )
        # Extract year from title or release_date
        self.movies_df['year'] = self.movies_df['release_date'].str.extract(r'(\d{4})').astype(
            float).fillna(0).astype(int)
        logger.info(f"Loaded {len(self.movies_df):,} movies")
        return self.movies_df

    def load_users(self) -> pd.DataFrame:
        """Load user demographic data."""
        path = os.path.join(self.data_dir, "u.user")
        self.users_df = pd.read_csv(
            path, sep='|', header=None,
            names=['user_id', 'gender', 'age', 'occupation', 'zip'],
            engine='python'
        )
        logger.info(f"Loaded {len(self.users_df):,} users")
        return self.users_df

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Load all data files."""
        self.load_ratings()
        self.load_movies()
        self.load_users()
        self.n_users = self.ratings_df['user_id'].nunique()
        self.n_items = self.ratings_df['movie_id'].nunique()
        logger.info(f"Dataset: {self.n_users} users, {self.n_items} items")
        return {
            'ratings': self.ratings_df,
            'movies': self.movies_df,
            'users': self.users_df
        }

    def build_user_item_matrix(self) -> pd.DataFrame:
        """
        Build the user-item rating matrix.

        Matrix R where R[u][i] = rating user u gave item i, 0 if unrated.
        Sparsity = 1 - (nnz / (n_users * n_items))
        """
        if self.ratings_df is None:
            self.load_ratings()
        self.user_item_matrix = self.ratings_df.pivot_table(
            index='user_id', columns='movie_id', values='rating', fill_value=0
        )
        sparsity = 1 - (self.ratings_df.shape[0] /
                        (self.user_item_matrix.shape[0] * self.user_item_matrix.shape[1]))
        logger.info(f"User-item matrix: {self.user_item_matrix.shape}, sparsity={sparsity:.3%}")
        return self.user_item_matrix

    def get_train_test_split(
        self, test_size: float = 0.2, random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split ratings into train and test sets.
        We use a per-user strategy: for each user, hold out `test_size` fraction of ratings.
        """
        if self.ratings_df is None:
            self.load_ratings()
        train_list, test_list = [], []
        for _, group in self.ratings_df.groupby('user_id'):
            if len(group) < 5:
                train_list.append(group)
                continue
            tr, te = train_test_split(group, test_size=test_size, random_state=random_state)
            train_list.append(tr)
            test_list.append(te)
        train_df = pd.concat(train_list).reset_index(drop=True)
        test_df = pd.concat(test_list).reset_index(drop=True)
        logger.info(f"Train: {len(train_df):,}, Test: {len(test_df):,}")
        return train_df, test_df

    def get_statistics(self) -> Dict:
        """Return descriptive statistics about the dataset."""
        if self.ratings_df is None:
            self.load_all()
        stats = {
            'n_ratings': len(self.ratings_df),
            'n_users': self.ratings_df['user_id'].nunique(),
            'n_items': self.ratings_df['movie_id'].nunique(),
            'rating_mean': self.ratings_df['rating'].mean(),
            'rating_std': self.ratings_df['rating'].std(),
            'rating_distribution': self.ratings_df['rating'].value_counts().to_dict(),
            'sparsity': 1 - len(self.ratings_df) / (
                self.ratings_df['user_id'].nunique() * self.ratings_df['movie_id'].nunique()
            ),
            'avg_ratings_per_user': self.ratings_df.groupby('user_id').size().mean(),
            'avg_ratings_per_item': self.ratings_df.groupby('movie_id').size().mean(),
        }
        return stats

    def normalize_ratings(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Mean-center ratings per user.
        r̃(u,i) = r(u,i) - μ_u
        where μ_u = mean rating of user u
        """
        user_means = df.groupby('user_id')['rating'].mean()
        df = df.copy()
        df['rating_normalized'] = df.apply(
            lambda row: row['rating'] - user_means[row['user_id']], axis=1
        )
        return df

    def get_genre_matrix(self) -> pd.DataFrame:
        """Return binary genre feature matrix for all movies."""
        if self.movies_df is None:
            self.load_movies()
        return self.movies_df.set_index('movie_id')[GENRES].fillna(0).astype(int)

    def get_movie_title(self, movie_id: int) -> str:
        """Lookup movie title by ID."""
        if self.movies_df is None:
            self.load_movies()
        row = self.movies_df[self.movies_df['movie_id'] == movie_id]
        if row.empty:
            return f"Movie {movie_id}"
        return row.iloc[0]['title']
