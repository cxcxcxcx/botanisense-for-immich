"""Taxonomy is opt-in on /api/results.

The species/genus/family summary is ~2.6 MB of JSON (459 KB gzipped) for
a 5k-species library. It used to ride on EVERY /api/results response and
was stored inside each cached (filter, sort) entry. On first paint that
meant three redundant copies: Welcome's "how many photos" probe,
FilterCards' "all" tile probe, and the grid fetch — each paying 459 KB
for data only the Level-1 taxonomy cards render.

Pins:
  - `taxonomy` is empty unless `include_taxonomy=1` is passed;
  - the opt-in path still returns the real summary (so the cards work);
  - the summary is not baked into the results cache (a later request
    without the flag must not inherit it, and one WITH the flag must
    still get fresh data after an invalidation).
"""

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


def _seed(db_path: Path) -> None:
    import storage  # noqa: E402
    with storage.connect(db_path) as conn:
        for aid in ("a-1", "a-2"):
            conn.execute(
                "INSERT INTO assets "
                "(asset_id, original_file_name, original_url, thumbnail_url, "
                " captured_at) VALUES (?, ?, ?, ?, ?)",
                (aid, f"{aid}.jpg", f"http://x/{aid}", f"http://t/{aid}",
                 "2025-01-01T00:00:00Z"),
            )
            conn.execute(
                "INSERT INTO taxon_scores (asset_id, rank, taxon_name, score) "
                "VALUES (?, 'kingdom', 'Plantae', ?)",
                (aid, 0.90),
            )
            conn.execute(
                "INSERT INTO predictions "
                "(asset_id, rank, position, species, genus, family, score) "
                "VALUES (?, 'species', 0, ?, ?, ?, ?)",
                (aid, "Rosa canina", "Rosa", "Rosaceae", 0.8),
            )
        conn.commit()


def _hit(query: str = ""):
    import storage  # noqa: E402
    from fastapi.testclient import TestClient
    import app  # noqa: E402
    storage._GLOBAL_NEAR_DUP_CACHE = {}
    with TestClient(app.app) as client:
        r = client.get(f"/api/results?{query}" if query else "/api/results")
    r.raise_for_status()
    return r.json()


def test_taxonomy_is_empty_by_default(db_path):
    _seed(db_path)
    resp = _hit("page_size=1")
    assert resp["taxonomy"] == {}, (
        "the taxonomy summary must be opt-in; a bare /api/results call "
        "was paying 459 KB for data only the filter cards render"
    )
    assert len(resp["results"]) == 1


def test_include_taxonomy_returns_the_summary(db_path):
    _seed(db_path)
    resp = _hit("page_size=1&include_taxonomy=1")
    assert resp["taxonomy"]["species"][0]["name"] == "Rosa canina"
    assert resp["taxonomy"]["genus"][0]["name"] == "Rosa"
    assert resp["taxonomy"]["family"][0]["name"] == "Rosaceae"


def test_cached_results_do_not_carry_the_taxonomy(db_path):
    """A request WITH the flag warms the results cache. A later request
    WITHOUT it must still come back without the summary — the cache
    stores rows, not the per-request taxonomy blob."""
    _seed(db_path)
    with_tax = _hit("page_size=1&include_taxonomy=1")
    assert with_tax["taxonomy"], "sanity: the opt-in path returned a summary"

    without = _hit("page_size=1")
    assert without["taxonomy"] == {}, (
        "the taxonomy blob leaked out of the shared results cache"
    )


def test_taxonomy_tracks_data_changes_after_invalidation(db_path):
    """The summary is memoized separately from the results cache, so it
    must be dropped by the same invalidation hook — otherwise a pipeline
    run that adds a species leaves the cards showing the old counts."""
    _seed(db_path)
    first = _hit("page_size=1&include_taxonomy=1")
    assert first["taxonomy"]["species"][0]["n"] == 2

    import storage  # noqa: E402
    import app  # noqa: E402
    with storage.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO assets "
            "(asset_id, original_file_name, original_url, thumbnail_url, "
            " captured_at) VALUES (?, ?, ?, ?, ?)",
            ("a-3", "a-3.jpg", "http://x/a-3", "http://t/a-3",
             "2025-02-01T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO taxon_scores (asset_id, rank, taxon_name, score) "
            "VALUES ('a-3', 'kingdom', 'Plantae', 0.9)"
        )
        conn.execute(
            "INSERT INTO predictions "
            "(asset_id, rank, position, species, genus, family, score) "
            "VALUES ('a-3', 'species', 0, 'Rosa canina', 'Rosa', 'Rosaceae', 0.8)"
        )
        conn.commit()
    app._invalidate_results_cache()

    second = _hit("page_size=1&include_taxonomy=1")
    assert second["taxonomy"]["species"][0]["n"] == 3, (
        "taxonomy memo survived an invalidation — the cards would show "
        "stale counts after a pipeline run"
    )
