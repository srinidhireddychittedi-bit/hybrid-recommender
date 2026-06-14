from setuptools import setup, find_packages

setup(
    name="hybrid-recommender",
    version="1.0.0",
    description="Hybrid Movie Recommendation System using MovieLens 100K",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "streamlit>=1.28.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "jupyter>=1.0.0", "notebook>=6.5.0"],
    },
)
