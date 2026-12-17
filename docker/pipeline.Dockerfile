FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/chaimaehassari/MovieRecommender"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser

COPY --chown=10001:10001 requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=10001:10001 src/__init__.py ./src/__init__.py
COPY --chown=10001:10001 src/db.py ./src/db.py
COPY --chown=10001:10001 src/ratings_ingest.py ./src/ratings_ingest.py
COPY --chown=10001:10001 src/user_item_matrix.py ./src/user_item_matrix.py
COPY --chown=10001:10001 src/similarity.py ./src/similarity.py
COPY --chown=10001:10001 src/recommend.py ./src/recommend.py
COPY --chown=10001:10001 src/pipeline.py ./src/pipeline.py
COPY --chown=10001:10001 data/sample/ ./data/sample/

USER 10001

ENTRYPOINT ["python", "-m", "src.pipeline"]
CMD ["--input", "data/sample"]
