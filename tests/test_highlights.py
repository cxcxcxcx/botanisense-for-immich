"""highlights.py: season picks, on-this-day photos, plant-group profile."""

from __future__ import annotations

import datetime as dt

import pytest

import highlights
import storage


@pytest.fixture
def conn(tmp_path):
    db = tmp_path / "h.db"
    storage.init_db(db)
    with storage.connect(db) as c:
        yield c


def _add(conn, aid, ts, cid, species, *, person=0, lat=None, lng=None, w=0.5, score=0.9):
    conn.execute(
        "INSERT INTO assets (asset_id, original_file_name, original_url, thumbnail_url, captured_at,"
        " has_person, latitude, longitude) VALUES (?, ?, 'o', 't', ?, ?, ?, ?)",
        (aid, f"{aid}.jpg", ts, person, lat, lng),
    )
    did = conn.execute(
        "INSERT INTO detections (asset_id, label, score, x, y, w, h) VALUES (?, 'plant', 0.9, 0.1, 0.1, ?, ?)",
        (aid, w, w),
    ).lastrowid
    genus = species.split()[0]
    conn.execute(
        "INSERT INTO bbox_predictions (detection_id, rank, position, species, common_name, score, kingdom, family, genus)"
        " VALUES (?, 'species', 0, ?, '', ?, 'Plantae', 'F', ?)",
        (did, species, score, genus),
    )
    conn.execute("INSERT INTO bbox_clusters (detection_id, cluster_id) VALUES (?, ?)", (did, cid))
    return did


def _library(conn):
    # Camellia: every winter. Rosa: every summer.
    for year in (2023, 2024, 2025):
        for d in (5, 20, 24):
            _add(conn, f"cam-{year}-{d}", f"{year}-12-{d:02d}T12:00:00Z", 0, "Camellia japonica",
                 lat=37.0, lng=-122.0)
            _add(conn, f"ros-{year}-{d}", f"{year}-06-{d:02d}T12:00:00Z", 1, "Rosa chinensis")


def test_season_picks_the_plant_of_this_time_of_year(conn):
    _library(conn)
    got = highlights.home(conn, dt.date(2026, 12, 24))
    assert [s["cluster_id"] for s in got["season"]] == [0]
    s = got["season"][0]
    assert (s["n_season"], s["n_total"], s["n_years"]) == (6, 9, 3)
    assert [s["cluster_id"] for s in highlights.home(conn, dt.date(2026, 6, 15))["season"]] == [1]


def test_season_needs_more_than_one_year(conn):
    _library(conn)
    for d in range(18, 28):
        _add(conn, f"trip-{d}", f"2024-12-{d}T12:00:00Z", 2, "Cocos nucifera")
    got = highlights.home(conn, dt.date(2026, 12, 24))
    assert 2 not in [s["cluster_id"] for s in got["season"]]


def test_memories_are_earlier_years_and_collapse_bursts(conn):
    _library(conn)
    _add(conn, "burst", "2025-12-24T12:00:30Z", 0, "Camellia japonica")
    _add(conn, "today", "2026-12-24T09:00:00Z", 0, "Camellia japonica")
    mem = highlights.home(conn, dt.date(2026, 12, 24))["memories"]
    assert [m["year"] for m in mem] == [2025, 2024, 2023]
    assert mem[0]["count"] == 2 and len(mem[0]["photos"]) == 1


def test_season_wraps_around_new_year(conn):
    _library(conn)
    assert highlights._day_distance("2025-12-30T00:00:00Z", dt.date(2026, 1, 2)) == 3
    assert highlights.home(conn, dt.date(2026, 1, 2))["season"][0]["cluster_id"] == 0


def test_cover_avoids_people_and_tiny_crops(conn):
    _library(conn)
    _add(conn, "person", "2025-12-22T12:00:00Z", 0, "Camellia japonica", person=1, score=1.0)
    _add(conn, "tiny", "2025-12-23T12:00:00Z", 0, "Camellia japonica", w=0.05, score=1.0)
    cover = highlights.home(conn, dt.date(2026, 12, 24))["season"][0]["cover"]
    assert cover["asset_id"] not in ("person", "tiny")


def test_profile(conn):
    _library(conn)
    p = highlights.profile(conn, 0)
    assert p["n_assets"] == 9
    assert p["months"] == [0] * 11 + [9]
    assert p["years"] == [{"year": y, "count": 3} for y in (2023, 2024, 2025)]
    assert len(p["points"]) == 9 and p["points"][0]["asset_id"] == "cam-2025-24"
    assert highlights.profile(conn, 99) is None


def test_asset_groups(conn):
    _library(conn)
    got = highlights.asset_groups(conn, "cam-2025-24")
    assert [(g["cluster_id"], g["n_assets"]) for g in got] == [(0, 9)]
    assert highlights.asset_groups(conn, "nope") == []


def test_groups_in_counts_photos_per_named_group(conn):
    _library(conn)
    got = highlights.groups_in(conn, ["cam-2023-5", "cam-2023-20", "ros-2023-5", "missing"])
    assert [(g["cluster_id"], g["count"]) for g in got] == [(0, 2), (1, 1)]
    assert highlights.groups_in(conn, []) == []


def test_place_filter_takes_several_places(tmp_path, monkeypatch):
    import app

    db = tmp_path / "p.db"
    storage.init_db(db)
    with storage.connect(db) as c:
        for i, (lat, n) in enumerate([(37.0, 3), (38.0, 2), (39.0, 1)]):
            for k in range(n):
                _add(c, f"p{i}-{k}", "2024-05-01T00:00:00Z", 0, "Rosa chinensis", lat=lat, lng=-122.0)
        c.commit()
    monkeypatch.setattr(app, "DB_PATH", db)
    one = app._resolve_place_assets("loc-0", "fine", 1, "include", include_non_plants=True)
    two = app._resolve_place_assets("loc-0,loc-2", "fine", 1, "include", include_non_plants=True)
    assert len(one) == 3
    assert len(two) == 4 and set(one) < set(two)
