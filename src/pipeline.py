from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
from sqlalchemy.engine import Engine

from src.db import engine as create_engine_from_env
from src.ratings_ingest import clean_ratings
from src.recommend import recommend_movies
from src.similarity import calculate_user_similarity
from src.user_item_matrix import create_user_item_matrix


LOGGER = logging.getLogger(__name__)

RECOMMENDATIONS_TABLE = "recommendations"
MOVIE_STATS_TABLE = "movie_stats"
DEFAULT_TOP_N = 10
MIN_RECOMMENDATION_RATING = 1.0
MAX_RECOMMENDATION_RATING = 5.0


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the MovieRecommender batch pipeline and load results into PostgreSQL."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a ratings CSV file or a directory containing ratings CSV files.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help="Maximum number of recommendations to generate per user (default: 10).",
    )
    return parser.parse_args(argv)


def resolve_input_csv(input_path: str | Path) -> Path:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {path}")

    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Input file must be a CSV: {path}")
        return path

    if path.is_dir():
        preferred = [path / "ratings.csv", path / "ratings_sample.csv"]
        for candidate in preferred:
            if candidate.is_file():
                return candidate
        csv_files = sorted(p for p in path.glob("*.csv") if p.is_file())
        if not csv_files:
            raise FileNotFoundError(f"No CSV file found in directory: {path}")
        return csv_files[0]

    raise ValueError(f"Input path must be a file or directory: {path}")


def load_and_prepare_ratings(input_path: str | Path) -> pd.DataFrame:
    csv_path = resolve_input_csv(input_path)
    LOGGER.info("Loading ratings from %s", csv_path)
    raw_df = pd.read_csv(csv_path)
    cleaned = clean_ratings(raw_df)
    if cleaned.empty:
        raise ValueError("No valid ratings found after cleaning.")

    compatible = cleaned[
        (cleaned["rating"] >= MIN_RECOMMENDATION_RATING)
        & (cleaned["rating"] <= MAX_RECOMMENDATION_RATING)
    ].copy()
    dropped = len(cleaned) - len(compatible)
    if dropped:
        LOGGER.warning(
            "Dropped %s ratings outside [%s, %s] required by the recommendation engine.",
            dropped,
            MIN_RECOMMENDATION_RATING,
            MAX_RECOMMENDATION_RATING,
        )
    if compatible.empty:
        raise ValueError("No ratings compatible with the recommendation engine (1-5).")

    compatible["userId"] = compatible["userId"].astype(int)
    compatible["movieId"] = compatible["movieId"].astype(int)
    compatible["rating"] = compatible["rating"].astype(float)
    LOGGER.info(
        "Prepared %s ratings (%s users, %s movies).",
        len(compatible),
        compatible["userId"].nunique(),
        compatible["movieId"].nunique(),
    )
    return compatible.reset_index(drop=True)


def build_recommendations(ratings_df: pd.DataFrame, top_n: int = DEFAULT_TOP_N) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("top_n must be >= 1")

    ratings_matrix = create_user_item_matrix(ratings_df)
    LOGGER.info(
        "Built user-item matrix with shape %s (users x movies).",
        ratings_matrix.shape,
    )

    similarity_matrix = calculate_user_similarity(ratings_matrix)
    LOGGER.info("Computed user similarity matrix with shape %s.", similarity_matrix.shape)

    eligible_users = ratings_matrix.index[ratings_matrix.notna().any(axis=1)]
    frames: list[pd.DataFrame] = []
    for user_id in eligible_users:
        recs = recommend_movies(user_id, ratings_matrix, similarity_matrix, n=top_n)
        if recs.empty:
            continue
        recs = recs.copy()
        recs.insert(0, "user_id", int(user_id))
        recs["movie_id"] = recs["movie_id"].astype(int)
        recs["score"] = recs["score"].astype(float)
        recs["rank"] = recs["rank"].astype(int)
        frames.append(recs[["user_id", "movie_id", "score", "rank"]])

    if frames:
        result = pd.concat(frames, ignore_index=True)
    else:
        result = pd.DataFrame(columns=["user_id", "movie_id", "score", "rank"])

    LOGGER.info(
        "Generated %s recommendation rows for %s users.",
        len(result),
        result["user_id"].nunique() if not result.empty else 0,
    )
    return result


def build_movie_stats(ratings_df: pd.DataFrame) -> pd.DataFrame:
    grouped = ratings_df.groupby("movieId", as_index=False).agg(
        ratings_count=("rating", "size"),
        avg_rating=("rating", "mean"),
    )
    grouped = grouped.rename(columns={"movieId": "movie_id"})
    grouped["movie_id"] = grouped["movie_id"].astype(int)
    grouped["ratings_count"] = grouped["ratings_count"].astype(int)
    grouped["avg_rating"] = grouped["avg_rating"].astype(float).round(6)
    grouped = grouped.sort_values(
        by=["ratings_count", "avg_rating", "movie_id"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    LOGGER.info("Built movie stats for %s movies.", len(grouped))
    return grouped[["movie_id", "ratings_count", "avg_rating"]]


def load_dataframe_to_postgres(
    df: pd.DataFrame,
    table_name: str,
    db_engine: Engine,
    *,
    if_exists: str = "replace",
) -> None:
    LOGGER.info("Loading %s rows into table '%s' (if_exists=%s).", len(df), table_name, if_exists)
    df.to_sql(
        table_name,
        db_engine,
        if_exists=if_exists,
        index=False,
        method="multi",
        chunksize=1000,
    )


def load_results_to_postgres(
    recommendations_df: pd.DataFrame,
    movie_stats_df: pd.DataFrame,
    db_engine: Engine | None = None,
) -> None:
    active_engine = db_engine or create_engine_from_env()
    try:
        with active_engine.begin() as connection:
            load_dataframe_to_postgres(
                recommendations_df,
                RECOMMENDATIONS_TABLE,
                connection,
                if_exists="replace",
            )
            load_dataframe_to_postgres(
                movie_stats_df,
                MOVIE_STATS_TABLE,
                connection,
                if_exists="replace",
            )
    except Exception:
        LOGGER.exception("Failed to load pipeline results into PostgreSQL.")
        raise
    LOGGER.info("PostgreSQL load completed successfully.")


def run_pipeline(input_path: str | Path, top_n: int = DEFAULT_TOP_N) -> dict[str, pd.DataFrame]:
    ratings_df = load_and_prepare_ratings(input_path)
    recommendations_df = build_recommendations(ratings_df, top_n=top_n)
    movie_stats_df = build_movie_stats(ratings_df)
    load_results_to_postgres(recommendations_df, movie_stats_df)
    return {
        "ratings": ratings_df,
        "recommendations": recommendations_df,
        "movie_stats": movie_stats_df,
    }


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    try:
        result = run_pipeline(args.input, top_n=args.top_n)
    except Exception as exc:
        LOGGER.error("Pipeline failed: %s", exc)
        return 1

    LOGGER.info(
        "Pipeline finished: %s ratings, %s recommendations, %s movie_stats rows.",
        len(result["ratings"]),
        len(result["recommendations"]),
        len(result["movie_stats"]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
