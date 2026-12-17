from pathlib import Path

import pandas as pd
import pytest

from src import pipeline


SAMPLE_DIR = Path('data/sample')
SAMPLE_FILE = SAMPLE_DIR / 'ratings_sample.csv'


def test_resolve_input_csv_prefers_ratings_csv(tmp_path):
    (tmp_path / 'other.csv').write_text('userId,movieId,rating\n1,1,5\n', encoding='utf-8')
    preferred = tmp_path / 'ratings.csv'
    preferred.write_text('userId,movieId,rating\n1,1,5\n', encoding='utf-8')

    resolved = pipeline.resolve_input_csv(tmp_path)

    assert resolved == preferred


def test_resolve_input_csv_accepts_file():
    resolved = pipeline.resolve_input_csv(SAMPLE_FILE)
    assert resolved == SAMPLE_FILE


def test_resolve_input_csv_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        pipeline.resolve_input_csv(tmp_path / 'nope')


def test_load_and_prepare_ratings_drops_out_of_range_for_recommender():
    # sample contains a 0.5 rating which is valid for ingest but not for recommender (1-5)
    df = pipeline.load_and_prepare_ratings(SAMPLE_FILE)
    assert not df.empty
    assert (df['rating'] >= 1.0).all()
    assert (df['rating'] <= 5.0).all()
    assert set(['userId', 'movieId', 'rating']).issubset(df.columns)


def test_build_recommendations_returns_expected_schema():
    ratings_df = pipeline.load_and_prepare_ratings(SAMPLE_FILE)
    recs = pipeline.build_recommendations(ratings_df, top_n=5)

    assert list(recs.columns) == ['user_id', 'movie_id', 'score', 'rank']
    assert (recs['rank'] >= 1).all()
    assert (recs['rank'] <= 5).all()
    # no duplicate (user_id, movie_id)
    assert not recs.duplicated(subset=['user_id', 'movie_id']).any()
    # ranks are 1..n per user
    for user_id, group in recs.groupby('user_id'):
        assert group['rank'].tolist() == list(range(1, len(group) + 1))


def test_build_movie_stats_schema_and_values():
    ratings_df = pipeline.load_and_prepare_ratings(SAMPLE_FILE)
    stats = pipeline.build_movie_stats(ratings_df)

    assert list(stats.columns) == ['movie_id', 'ratings_count', 'avg_rating']
    assert len(stats) == ratings_df['movieId'].nunique()
    assert (stats['ratings_count'] > 0).all()
    assert ((stats['avg_rating'] >= 1.0) & (stats['avg_rating'] <= 5.0)).all()


def test_load_dataframe_to_postgres_uses_to_sql(monkeypatch):
    class FakeDF:
        def __init__(self):
            self.calls = []

        def __len__(self):
            return 3

        def to_sql(self, *args, **kwargs):
            self.calls.append((args, kwargs))

    df = FakeDF()
    engine = object()
    pipeline.load_dataframe_to_postgres(df, 'recommendations', engine, if_exists='replace')
    args, kwargs = df.calls[0]
    assert args[0] == 'recommendations'
    assert args[1] is engine
    assert kwargs['if_exists'] == 'replace'
    assert kwargs['index'] is False
    assert kwargs['method'] == 'multi'
    assert kwargs['chunksize'] == 1000


def test_load_results_to_postgres_calls_both_tables(monkeypatch):
    calls = []

    def fake_load(df, table_name, db_engine, if_exists='replace'):
        calls.append((table_name, len(df), if_exists, db_engine))

    class FakeBegin:
        def __enter__(self):
            return 'connection'

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeEngine:
        def begin(self):
            return FakeBegin()

    monkeypatch.setattr(pipeline, 'load_dataframe_to_postgres', fake_load)

    recs = pd.DataFrame([{'user_id': 1, 'movie_id': 10, 'score': 4.2, 'rank': 1}])
    stats = pd.DataFrame([{'movie_id': 10, 'ratings_count': 2, 'avg_rating': 4.0}])
    pipeline.load_results_to_postgres(recs, stats, db_engine=FakeEngine())

    assert calls == [
        ('recommendations', 1, 'replace', 'connection'),
        ('movie_stats', 1, 'replace', 'connection'),
    ]


def test_run_pipeline_orchestrates_and_loads(monkeypatch):
    ratings_df = pd.DataFrame({'userId': [1], 'movieId': [10], 'rating': [5.0]})
    recs_df = pd.DataFrame([{'user_id': 1, 'movie_id': 20, 'score': 4.0, 'rank': 1}])
    stats_df = pd.DataFrame([{'movie_id': 10, 'ratings_count': 1, 'avg_rating': 5.0}])
    loaded = {}

    monkeypatch.setattr(pipeline, 'load_and_prepare_ratings', lambda p: ratings_df)
    monkeypatch.setattr(pipeline, 'build_recommendations', lambda df, top_n=10: recs_df)
    monkeypatch.setattr(pipeline, 'build_movie_stats', lambda df: stats_df)
    monkeypatch.setattr(pipeline, 'load_results_to_postgres', lambda r, s, db_engine=None: loaded.setdefault('ok', (r, s, db_engine)))

    result = pipeline.run_pipeline('data/sample', top_n=7)

    assert result['ratings'] is ratings_df
    assert result['recommendations'] is recs_df
    assert result['movie_stats'] is stats_df
    assert loaded['ok'][0] is recs_df
    assert loaded['ok'][1] is stats_df


def test_main_returns_nonzero_on_error(monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError('db down')

    monkeypatch.setattr(pipeline, 'run_pipeline', boom)
    code = pipeline.main(['--input', 'data/sample'])
    assert code == 1


def test_main_success(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        'run_pipeline',
        lambda input_path, top_n=10: {
            'ratings': pd.DataFrame([1]),
            'recommendations': pd.DataFrame([1, 2]),
            'movie_stats': pd.DataFrame([1]),
        },
    )
    code = pipeline.main(['--input', 'data/sample', '--top-n', '5'])
    assert code == 0
