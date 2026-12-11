"""diary_match: cloud photo -> Immich asset rules, and the seed search."""
from __future__ import annotations

import numpy as np

import diary_match as dm


class FakeImmich:
    """search_metadata over a fixed asset list; thumbnail returns the id."""

    def __init__(self, assets: list[dict]):
        self.assets = assets

    def search_metadata(self, body: dict) -> list[dict]:
        out = []
        for a in self.assets:
            if "originalFileName" in body:
                if body["originalFileName"] in a["originalFileName"].lower():
                    out.append(a)
                continue
            t = dm._parse_ts(a["fileCreatedAt"])
            if dm._parse_ts(body["takenAfter"]) <= t <= dm._parse_ts(body["takenBefore"]):
                out.append(a)
        return out

    def thumbnail(self, asset_id: str) -> bytes:
        return asset_id.encode()


class FakeVerifier:
    """encode(bytes) -> a fixed vector per asset id."""

    def __init__(self, vecs: dict[str, np.ndarray], version: str = "pkg/abcd1234"):
        self.vecs = vecs
        self.model_version = version
        self.available = True

    def encode(self, b: bytes) -> np.ndarray:
        v = self.vecs[b.decode()]
        return v / np.linalg.norm(v)


def _asset(aid, name, t, **kw):
    return {"id": aid, "originalFileName": name, "fileCreatedAt": t, "type": "IMAGE",
            "visibility": "timeline", **kw}


def _unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=768).astype(np.float32)
    return v / np.linalg.norm(v)


def test_samsung_name_from_exif_and_mediastore_id_ignored():
    p = dm.CloudPhoto(id="c", original_name="1000011520", date_time_original="2026:03:11 09:38:58")
    assert dm.filename_keys(p) == {"20260311_093858"}


def test_motion_photo_still_is_found_seconds_before_shutter():
    # Immich: hidden motion video at the shutter time, still 2.4 s earlier.
    src = FakeImmich([
        _asset("vid", "20260311_093855.mp4", "2026-03-11T16:38:58Z", type="VIDEO", visibility="hidden"),
        _asset("still", "20260311_093855.jpg", "2026-03-11T16:38:55.6Z"),
        _asset("other", "20260311_094133.jpg", "2026-03-11T16:41:33Z"),
    ])
    p = dm.CloudPhoto(id="c", original_name="1000011520", captured_at="2026-03-11T16:38:58+00:00",
                      date_time_original="2026:03:11 09:38:58")
    r = dm.match_photo(src, p)
    assert r["status"] == "matched" and r["asset_id"] == "still" and r["method"] == "heuristic"


def test_heic_jpg_pair_is_one_photo_with_two_copies():
    src = FakeImmich([
        _asset("heic", "IMG_0114.HEIC", "2026-10-25T12:39:06Z"),
        _asset("jpg", "IMG_0114.jpg", "2026-10-25T12:39:06Z"),
    ])
    p = dm.CloudPhoto(id="c", original_name="DB74/L0/001", captured_at="2026-10-25T12:39:06+00:00")
    r = dm.match_photo(src, p)
    assert r["status"] == "matched"
    assert set(r["asset_ids"]) == {"heic", "jpg"}


def test_burst_resolved_by_same_model_vector():
    v_true, v_burst = _unit(1), _unit(2)
    v_near = 0.6 * v_true + 0.4 * v_burst  # a burst neighbour that looks alike
    src = FakeImmich([
        _asset("a", "20250607_133332.jpg", "2025-06-07T20:33:32Z"),
        _asset("b", "20250607_133338.jpg", "2025-06-07T20:33:36Z"),
    ])
    ver = FakeVerifier({"a": v_true, "b": v_near})
    p = dm.CloudPhoto(id="c", original_name="1000002376", captured_at="2025-06-07T20:33:36+00:00",
                      vector=v_true.tolist(), model_version="pkg/abcd1234")
    # Heuristic picks the nearest time (b) ...
    assert dm.match_photo(src, p)["asset_id"] == "b"
    # ... the vector picks the right one.
    r = dm.match_photo(src, p, ver)
    assert r["status"] == "matched" and r["asset_id"] == "a" and r["method"] == "s0"


def test_vector_from_another_model_version_is_not_used():
    src = FakeImmich([_asset("a", "x.jpg", "2025-06-07T20:33:32Z")])
    ver = FakeVerifier({"a": _unit(1)})
    p = dm.CloudPhoto(id="c", captured_at="2025-06-07T20:33:32+00:00",
                      vector=_unit(1).tolist(), model_version="pkg/OTHER")
    assert dm.match_photo(src, p, ver)["method"] == "heuristic"


def test_counter_filename_alone_is_not_a_match():
    # IMG_1459 wraps every 10k shots: a name-only hit from another year is not the photo.
    src = FakeImmich([_asset("old", "IMG_1459.HEIC", "2026-03-20T17:14:20Z")])
    p = dm.CloudPhoto(id="c", original_name="IMG_1459.jpg", captured_at="2025-05-11T23:07:12+00:00")
    assert dm.match_photo(src, p)["status"] == "none"


def test_dated_filename_survives_a_wrong_cloud_time():
    # Cloud stored the upload time; the Samsung name still pins the photo.
    src = FakeImmich([_asset("a", "20260608_153314.jpg", "2026-06-08T22:33:14Z")])
    p = dm.CloudPhoto(id="c", original_name="20260608_153314.jpg", captured_at="2026-09-12T18:14:12+00:00")
    r = dm.match_photo(src, p)
    assert r["status"] == "matched" and r["asset_id"] == "a"


def test_in_app_camera_name_carries_capture_time():
    src = FakeImmich([_asset("a", "JPEG_20260217_145513_1.jpg", "2026-02-17T22:55:27.6Z")])
    p = dm.CloudPhoto(id="c", original_name="camera-1771368928367.jpg")
    assert dm.match_photo(src, p)["asset_id"] == "a"


def test_similar_to_seeds_max_over_seeds_and_excludes():
    a, b = _unit(10), _unit(11)
    rows = np.stack([a, b, 0.9 * a + 0.1 * _unit(12), 0.9 * b + 0.1 * _unit(13), _unit(14)])
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    index = {
        "ids": [("box", 1), ("photo", "s2"), ("photo", "near_a"), ("box", 4), ("photo", "far")],
        "matrix": rows.astype(np.float32),
        "asset_by_pos": ["s1", "s2", "near_a", "near_b", "far"],
    }
    hits = dm.similar_to_seeds(index, [0, 1], exclude_assets={"s1", "s2"}, k=10, min_sim=0.5)
    assert [h["asset_id"] for h in hits] == ["near_a", "near_b"] or \
           [h["asset_id"] for h in hits] == ["near_b", "near_a"]
    by = {h["asset_id"]: h for h in hits}
    assert by["near_b"]["kind"] == "box" and by["near_b"]["detection_id"] == 4
    assert by["near_a"]["seed"] == 0 and by["near_b"]["seed"] == 1


def test_seed_rows_pick_box_by_iou():
    index = {"index": {("box", 7): 0, ("box", 8): 1, ("photo", "s"): 2}}
    dets = {"s": [
        {"id": 7, "x": 0.0, "y": 0.0, "w": 0.3, "h": 0.3},
        {"id": 8, "x": 0.5, "y": 0.5, "w": 0.5, "h": 0.5},
    ]}
    # diary box [y0, x0, y1, x1] in 0..1000 covering the lower-right plant
    assert dm.seed_rows(index, dets, ["s"], [500, 500, 1000, 1000]) == [1, 2]
    assert dm.seed_rows(index, dets, ["s"], None) == [2]


def test_link_cloud_fields_and_s0_index_roundtrip(tmp_path):
    import storage

    db = tmp_path / "s.db"
    storage.init_db(db)
    v = _unit(3)
    with storage.connect(db) as conn:
        conn.execute("INSERT INTO assets (asset_id, original_file_name, original_url, thumbnail_url) "
                     "VALUES ('a1','x.jpg','','')")
        conn.execute("INSERT INTO embeddings (asset_id, dim, vector) VALUES ('a1', 768, ?)",
                     (_unit(4).tobytes(),))
        storage.upsert_botanisense_link(conn, {
            "cloud_photo_id": "c1", "status": "matched", "method": "s0", "asset_id": "u1",
            "asset_ids": ["u1"], "cloud_name": "1000011520", "cloud_captured_at": "2026-12-06T00:00:00Z",
            "cloud_vector": v.tolist(), "cloud_model_version": "pkg/abcd1234",
        })
        # s0 row for an unscanned asset is stored but not searchable (UI can't show it)
        storage.upsert_s0_embeddings(conn, [("a1", "pkg/abcd1234", v), ("u1", "pkg/abcd1234", v)])
    with storage.connect(db) as conn:
        link = storage.fetch_botanisense_links(conn, ["c1"])["c1"]
        assert link["cloud_name"] == "1000011520"
        assert np.allclose(link["cloud_vector"], v)
        idx = storage.s0_index(conn, "pkg/abcd1234")
        assert idx["asset_ids"] == ["a1"]
        assert abs(float(idx["matrix"][0] @ v) - 1.0) < 1e-5
