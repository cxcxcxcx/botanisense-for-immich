"""The grid's scroll bar: /api/results?include_index=1 labels where each
month / score band starts in the whole sorted list, and every sort is
applied server-side (a page is a true slice, so jumping to page N shows
rows N*size.. of the real order)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    p = tmp_path / "state.db"
    monkeypatch.setenv("DB_PATH", str(p))
    for mod in ("app", "storage", "clusters"):
        sys.modules.pop(mod, None)
    import storage  # noqa: E402
    storage.init_db(p)
    yield p
    storage._GLOBAL_NEAR_DUP_CACHE = None


ROWS = [
    # asset, captured_at, plantae score
    ("a1", "2025-02-10T09:00:00Z", 0.70),
    ("a2", "2025-02-01T09:00:00Z", 0.95),
    ("a3", "2024-08-15T12:00:00Z", 0.62),
    ("a4", None, 0.91),
]


def _seed(db_path: Path) -> None:
    import storage  # noqa: E402
    with storage.connect(db_path) as conn:
        for aid, ts, plantae in ROWS:
            conn.execute(
                "INSERT INTO assets (asset_id, original_file_name, original_url, thumbnail_url, captured_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (aid, f"{aid}.jpg", f"http://x/o/{aid}", f"http://x/t/{aid}", ts),
            )
            conn.execute(
                "INSERT INTO taxon_scores (asset_id, rank, taxon_name, score) VALUES (?, 'kingdom', 'Plantae', ?)",
                (aid, plantae),
            )
        conn.commit()


def _get(query: str) -> dict:
    import storage  # noqa: E402
    from fastapi.testclient import TestClient
    import app  # noqa: E402
    storage._GLOBAL_NEAR_DUP_CACHE = {}
    with TestClient(app.app) as client:
        r = client.get(f"/api/results?{query}")
    r.raise_for_status()
    return r.json()


def test_time_index_buckets_by_month_with_no_date_last(db_path):
    _seed(db_path)
    resp = _get("sort=time&page_size=2&include_index=1")
    assert resp["scroll_index"] == {
        "kind": "month",
        "n": 4,
        "buckets": [
            {"label": "2025-02", "start": 0, "count": 2},
            {"label": "2024-08", "start": 2, "count": 1},
            {"label": None, "start": 3, "count": 1},
        ],
    }
    # Page 1 is the true second slice of the order.
    assert [r["asset_id"] for r in _get("sort=time&page=1&page_size=2")["results"]] == ["a3", "a4"]


def test_index_only_when_asked(db_path):
    _seed(db_path)
    assert "scroll_index" not in _get("sort=time&page_size=2")


def test_plantae_sort_is_whole_list(db_path):
    _seed(db_path)
    first = _get("sort=plantae&page_size=2&include_index=1")
    assert [r["asset_id"] for r in first["results"]] == ["a2", "a4"]
    assert [r["asset_id"] for r in _get("sort=plantae&page=1&page_size=2")["results"]] == ["a1", "a3"]
    assert [b["label"] for b in first["scroll_index"]["buckets"]] == ["90%", "70%", "60%"]


def test_scroll_index_unit():
    import storage  # noqa: E402
    assert storage.scroll_index([{"species_score": 1.0}, {"species_score": None}], "score")["buckets"] == [
        {"label": "90%", "start": 0, "count": 1},
        {"label": None, "start": 1, "count": 1},
    ]
    assert storage.scroll_index([{}, {}], "area") == {"kind": "position", "n": 2, "buckets": []}
