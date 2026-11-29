"""Clean BioCLIP-2's vernacular names before they reach the DB.

The label table gives one common name per species from mixed sources;
thousands are Swedish/Danish or junk ("hortensia", "krypros",
"plants"). `common_name_fixes.json` (built by
scripts/build_common_name_fixes.py) maps species -> [upstream name,
fixed name]; "" means "no usable common name, show the scientific
name". A fix applies only when the upstream name matches, so a newer
label table is never rewritten by a stale entry.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

FIXES_PATH = Path(__file__).resolve().parent / "common_name_fixes.json"


@lru_cache(maxsize=1)
def _load() -> tuple[dict[str, tuple[str, str]], str]:
    try:
        raw = FIXES_PATH.read_bytes()
    except FileNotFoundError:
        return {}, ""
    data = json.loads(raw)
    fixes = {sp: (pair[0], pair[1]) for sp, pair in data.items()}
    return fixes, hashlib.sha256(raw).hexdigest()[:16]


def fixes() -> dict[str, tuple[str, str]]:
    return _load()[0]


def fixes_version() -> str:
    """Content hash of the fixes table ("" when it is missing)."""
    return _load()[1]


def clean(species: str | None, common_name: str | None) -> str:
    cn = common_name or ""
    fix = fixes().get(species or "")
    if fix is not None and fix[0] == cn:
        return fix[1]
    return cn
