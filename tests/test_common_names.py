"""BioCLIP-2's vernacular names are cleaned before users see them.

The label table's common names are pooled from many sources; thousands
are Swedish/Danish ("hortensia", "krypros") or junk ("plants"). They
surfaced as box-cluster titles. Pins:
  - clean() renames / drops via the fixes table, but only when the
    stored upstream name matches (a newer label table isn't rewritten);
  - inserts store the cleaned name;
  - init_db rewrites rows written before the fix, once per fixes
    version, and drops cached cluster names so they recompute.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIXES = {
    "Hydrangea macrophylla": ["hortensia", "Bigleaf hydrangea"],
    "Viola williamsii": ["bukettviol", ""],
    "Acer rubrum": ["red maple", "Red maple"],
}


@pytest.fixture
def cn(tmp_path, monkeypatch):
    for mod in ("storage", "common_names"):
        sys.modules.pop(mod, None)
    import common_names

    path = tmp_path / "common_name_fixes.json"
    path.write_text(json.dumps(FIXES))
    monkeypatch.setattr(common_names, "FIXES_PATH", path)
    common_names._load.cache_clear()
    yield common_names
    common_names._load.cache_clear()


def test_clean_rules(cn):
    assert cn.clean("Hydrangea macrophylla", "hortensia") == "Bigleaf hydrangea"
    assert cn.clean("Viola williamsii", "bukettviol") == ""
    assert cn.clean("Acer rubrum", "red maple") == "Red maple"
    # upstream name differs from the one the fix was built for: untouched
    assert cn.clean("Hydrangea macrophylla", "Bigleaf hydrangea") == "Bigleaf hydrangea"
    assert cn.clean("Hydrangea macrophylla", "Hortensia") == "Hortensia"
    assert cn.clean("Camellia japonica", "Camellia") == "Camellia"
    assert cn.clean(None, None) == ""


def test_shipped_table_fixes_the_reported_names():
    sys.modules.pop("common_names", None)
    import common_names

    common_names._load.cache_clear()
    assert common_names.fixes_version()
    assert common_names.clean("Hydrangea macrophylla", "hortensia") == "Bigleaf hydrangea"
    assert common_names.clean("Rosa lucieae", "krypros") == "Memorial rose"
    assert common_names.clean("Eschscholzia californica", "californian poppy") == "California poppy"
    assert common_names.clean("Tulipa gesneriana", "Garden tulip") == "Garden tulip"
    for raw, fixed in common_names.fixes().values():
        assert fixed == "" or fixed[0].isupper(), (raw, fixed)


def _rows(conn, table):
    return dict(conn.execute(
        f"SELECT species, common_name FROM {table} WHERE rank='species'"
    ).fetchall())


def test_insert_and_boot_migration(cn, tmp_path):
    import storage

    db = tmp_path / "state.db"
    storage.init_db(db)
    with storage.connect(db) as conn:
        conn.execute("INSERT INTO assets (asset_id, original_file_name, original_url, thumbnail_url) VALUES ('a1', 'a.jpg', '', '')")
        conn.commit()
        storage.replace_predictions(conn, asset_id="a1", rank="species", rows=[
            {"species": "Hydrangea macrophylla", "common_name": "hortensia", "score": 0.9},
        ])
        conn.commit()
        assert _rows(conn, "predictions") == {"Hydrangea macrophylla": "Bigleaf hydrangea"}

        # Rows written by an older version, before the fixes existed.
        conn.execute("DELETE FROM predictions")
        conn.executemany(
            "INSERT INTO predictions (asset_id, rank, position, species, common_name, score)"
            " VALUES ('a1', 'species', ?, ?, ?, 0.5)",
            [(0, "Viola williamsii", "bukettviol"), (1, "Acer rubrum", "red maple"),
             (2, "Camellia japonica", "Camellia")],
        )
        conn.execute(
            "INSERT INTO bbox_cluster_names (cluster_id, name, n_boxes, n_assets) VALUES (1, 'bukettviol', 1, 1)"
        )
        storage.set_album_meta(conn, storage._COMMON_NAME_FIXES_KEY, {"version": "old"})

    storage.init_db(db)
    with storage.connect(db) as conn:
        assert _rows(conn, "predictions") == {
            "Viola williamsii": "", "Acer rubrum": "Red maple",
            "Camellia japonica": "Camellia",
        }
        assert conn.execute("SELECT COUNT(*) FROM bbox_cluster_names").fetchone()[0] == 0
        meta = storage.get_album_meta(conn, storage._COMMON_NAME_FIXES_KEY)
        assert meta == {"version": cn.fixes_version(), "rows": 2}

        # Same version on the next boot: no rewrite.
        conn.execute("UPDATE predictions SET common_name='bukettviol' WHERE position=0")
        conn.commit()
    storage.init_db(db)
    with storage.connect(db) as conn:
        assert _rows(conn, "predictions")["Viola williamsii"] == "bukettviol"
