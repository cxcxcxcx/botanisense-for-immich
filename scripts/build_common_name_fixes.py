#!/usr/bin/env python3
"""Build common_name_fixes.json from BioCLIP-2's label table.

BioCLIP-2 ships one vernacular name per species
(TreeOfLife-200M `embeddings/txt_emb_species.json`), pooled from many
sources. Most capitalised names are English, but ~5,000 Plantae/Fungi
names are lowercase and those are mostly Swedish or Danish
("krypros", "sommarbegonia", "hortensia") or junk ("plants"), mixed
with some genuine lowercase English ("ivy", "white clover").

Rule, per (species, upstream name):

1. A hand-checked override in OVERRIDES wins.
2. Upstream names that start with a capital are kept.
3. A lowercase name is kept (first letter capitalised) only if it is
   ASCII and every word occurs >= MIN_WORD_COUNT times in the
   capitalised names of the whole table — a vocabulary that is
   overwhelmingly English. Otherwise it is dropped ("" — the UI falls
   back to the scientific name).

Only entries that change are written. Output is keyed by species and
records the upstream name too, so a fix never applies to a different
label-table version's name.

Usage:
    python scripts/build_common_name_fixes.py [path/to/txt_emb_species.json]
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "common_name_fixes.json"
MIN_WORD_COUNT = 5
JUNK = {"plants", "plant", "bacteria", "fungi", "animals"}

# Hand-checked English names for species that are common in garden /
# street photos and whose upstream name is non-English, too vague
# ("oak", "ash"), or wrong. Applied whatever the upstream name is.
OVERRIDES: dict[str, str] = {
    # non-English upstream names
    "Hydrangea macrophylla": "Bigleaf hydrangea",   # hortensia
    "Canna hybrida": "Canna",                        # kanna
    "Rosa lucieae": "Memorial rose",                 # krypros
    "Viola williamsii": "Garden viola",              # bukettviol
    "Rosa kordesii": "Kordesii rose",                # kordesii-ros
    "Claytonia perfoliata": "Miner's lettuce",       # vinterportlak
    "Tulipa greigii": "Greig's tulip",               # strimtulpan
    "Tulipa fosteriana": "Foster's tulip",           # eldtulpan
    "Begonia semperflorens-cultorum": "Wax begonia", # sommarbegonia
    "Heuchera brizoides": "Coral bells",             # hybridalunrot
    "Heuchera micrantha": "Crevice alumroot",        # småblommig alunrot
    "Narcissus hispanicus": "Spanish daffodil",      # stor påsklilja
    "Muscari azureum": "Azure grape hyacinth",       # dvärghyacint
    "Scilla mischtschenkoana": "Early squill",       # persisk blåstjärna
    "Hosta sieboldiana": "Siebold's hosta",          # daggfunkia
    "Lilium hollandicum": "Candlestick lily",        # flocklilja
    "Ilex meserveae": "Blue holly",                  # blå järnek
    # vague or odd English upstream names
    "Eschscholzia californica": "California poppy",
    "Hedera helix": "English ivy",
    "Taraxacum officinale": "Common dandelion",
    "Platanus occidentalis": "American sycamore",
    "Acer pseudoplatanus": "Sycamore maple",
    "Quercus robur": "English oak",
    "Conium maculatum": "Poison hemlock",
    "Cytisus scoparius": "Scotch broom",
    "Fraxinus americana": "White ash",
    "Phyllostachys aurea": "Golden bamboo",
    "Phyllostachys aureosulcata": "Yellow-groove bamboo",
    "Diospyros virginiana": "American persimmon",
    "Trifolium campestre": "Hop clover",
    "Petroselinum crispum": "Parsley",
    "Ocimum basilicum": "Sweet basil",
    "Petunia atkinsiana": "Garden petunia",
    "Dracaena trifasciata": "Snake plant",
    "Epipremnum aureum": "Pothos",
    "Monstera deliciosa": "Swiss cheese plant",
    "Impatiens walleriana": "Busy Lizzie",
    "Jacaranda mimosifolia": "Jacaranda",
    "Magnolia denudata": "Yulan magnolia",
    # wrong upstream names
    "Salix nigra": "Black willow",                   # "willow oak"
    "Robinia hispida": "Bristly locust",             # "black locust"
    "Prunus pensylvanica": "Pin cherry",             # "bird cherry"
    "Rhododendron canadense": "Rhodora",             # "azalea"
    "Heteromeles arbutifolia": "Toyon",              # "Chinese Hawthorn"
    "Tagetes erecta": "Mexican marigold",            # "French Marigold"
}

_TOK = re.compile(r"[\s\-'’/(),.]+")


def _words(s: str) -> list[str]:
    return [w for w in _TOK.split(s.lower()) if w]


def _default_source() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        repo_id="imageomics/TreeOfLife-200M",
        filename="embeddings/txt_emb_species.json",
        repo_type="dataset",
    ))


def build(names: list) -> dict[str, list[str]]:
    vocab: collections.Counter[str] = collections.Counter()
    for _taxa, cn in names:
        if cn and cn[0].isupper():
            vocab.update(_words(cn))

    out: dict[str, list[str]] = {}
    for taxa, cn in names:
        if len(taxa) < 7 or not taxa[5] or not taxa[6]:
            continue
        species = f"{taxa[5]} {taxa[6]}"
        if species in OVERRIDES:
            fixed = OVERRIDES[species]
        elif not cn or cn[0].isupper():
            continue
        elif (cn.isascii() and cn.lower() not in JUNK
              and all(vocab[w] >= MIN_WORD_COUNT for w in _words(cn))):
            fixed = cn[0].upper() + cn[1:]
        else:
            fixed = ""
        if fixed != cn:
            out[species] = [cn, fixed]
    return dict(sorted(out.items()))


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else _default_source()
    names = json.loads(src.read_text(encoding="utf-8"))
    fixes = build(names)
    missing = sorted(set(OVERRIDES) - set(fixes))
    if missing:
        print(f"warning: overrides not in the label table: {missing}")
    OUT.write_text(
        json.dumps(fixes, ensure_ascii=False, indent=0, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    dropped = sum(1 for _raw, fixed in fixes.values() if not fixed)
    print(f"{len(fixes)} fixes ({dropped} dropped, "
          f"{len(fixes) - dropped} renamed) -> {OUT}")


if __name__ == "__main__":
    main()
