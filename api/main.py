import os
import socket

from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import text

from src.db import engine

app = FastAPI(
    title="MovieRecommender API",
    version=os.getenv("APP_VERSION", "dev"),
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    db_engine = None
    try:
        db_engine = engine()
        with db_engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {"db": "ok"}
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="database unavailable",
        ) from exc
    finally:
        if db_engine is not None:
            db_engine.dispose()


@app.get("/version")
def version():
    return {
        "version": os.getenv("APP_VERSION", "dev"),
        "pod": socket.gethostname(),
    }


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = Query(default=10, ge=1, le=100)):
    db_engine = None
    try:
        db_engine = engine()
        with db_engine.connect() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT user_id, movie_id, score, rank
                    FROM recommendations
                    WHERE user_id = :user_id
                    ORDER BY rank ASC
                    LIMIT :k
                    """
                ),
                {"user_id": user_id, "k": k},
            ).mappings().all()

        return {
            "user_id": user_id,
            "recommendations": [dict(row) for row in rows],
        }
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="could not retrieve recommendations",
        ) from exc
    finally:
        if db_engine is not None:
            db_engine.dispose()


@app.get("/movies/popular")
def popular_movies(limit: int = Query(default=10, ge=1, le=100)):
    db_engine = None
    try:
        db_engine = engine()
        with db_engine.connect() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT movie_id, ratings_count, avg_rating
                    FROM movie_stats
                    ORDER BY ratings_count DESC, avg_rating DESC, movie_id ASC
                    LIMIT :limit
                    """
                ),
                {"limit": limit},
            ).mappings().all()

        return {"movies": [dict(row) for row in rows]}
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="could not retrieve popular movies",
        ) from exc
    finally:
        if db_engine is not None:
            db_engine.dispose()
