#!/usr/bin/env python
"""Fetch the Cognitive Atlas concept list for use with --restrict-to.

The Cognitive Atlas (Poldrack et al. 2011, Front. Neuroinform. 5:17) is a
curated ontology of cognitive concepts, built specifically to label neuroimaging
studies. Using it as the selection instrument means the map set is defined by a
published ontology rather than by anyone's judgement, which is the whole point:
document frequency alone cannot separate 'behavior' from 'written', because
frequency measures how often a word appears, not whether it names a construct.

    python fetch_cogat.py --out cogat_concepts.txt

Then:

    python neuroquery_maps.py --out census_cogat --reuse-matrix --no-nii \\
        --restrict-to cogat_concepts.txt --select 100 --strategy topfreq \\
        --dedup-threshold 0.90 --rank-by docfreq

The script reports how many concepts have a usable NeuroQuery map. Expect a
substantial shortfall: Cognitive Atlas concepts are mostly multi-word phrases
('auditory working memory', 'analogical reasoning') and NeuroQuery's vocabulary
is dominated by single words, so many will not match. That shortfall is worth
reporting in the Methods rather than hiding.

If the machine has no egress to cognitiveatlas.org, fetch the JSON anywhere
else and pass it with --from-json.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

API = "https://www.cognitiveatlas.org/api/v-alpha/concept"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="cogat_concepts.txt")
    p.add_argument("--url", default=API)
    p.add_argument("--from-json", default=None,
                   help="Read a previously downloaded JSON file instead of "
                        "calling the API.")
    p.add_argument("--include-aliases", action="store_true",
                   help="Also emit each concept's aliases as separate terms. "
                        "Raises the match rate against NeuroQuery but means a "
                        "concept can enter under a name the ontology treats as "
                        "secondary.")
    p.add_argument("--min-words", type=int, default=1)
    p.add_argument("--max-words", type=int, default=99,
                   help="Cap phrase length. NeuroQuery's vocabulary is mostly "
                        "one and two word terms, so --max-words 2 raises the "
                        "match rate at the cost of dropping specific concepts.")
    a = p.parse_args(argv)

    if a.from_json:
        data = json.loads(Path(a.from_json).read_text())
    else:
        print(f"[fetch] {a.url}")
        try:
            with urllib.request.urlopen(a.url, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            sys.exit(f"[fetch] failed: {type(e).__name__}: {e}\n"
                     f"  If this machine has no egress, download {a.url} "
                     f"elsewhere and pass --from-json.")

    if not isinstance(data, list):
        sys.exit(f"[fetch] unexpected payload: {type(data).__name__}")

    terms, aliases = [], []
    for c in data:
        name = (c.get("name") or "").strip()
        if name:
            terms.append(name)
        if a.include_aliases:
            for al in (c.get("alias") or "").split(","):
                al = al.strip()
                if al:
                    aliases.append(al)

    out = terms + aliases
    n_before = len(out)
    out = [t for t in out if a.min_words <= len(t.split()) <= a.max_words]
    seen, uniq = set(), []
    for t in out:
        k = " ".join(t.lower().split())
        if k not in seen:
            seen.add(k)
            uniq.append(k)

    Path(a.out).write_text("\n".join(uniq) + "\n")
    print(f"[cogat] {len(data)} concepts in the ontology")
    if a.include_aliases:
        print(f"[cogat] + {len(aliases)} aliases")
    if len(out) != n_before:
        print(f"[cogat] {n_before - len(out)} dropped by the word-count filter")
    print(f"[cogat] {len(uniq)} unique terms -> {a.out}")

    from collections import Counter
    wc = Counter(len(t.split()) for t in uniq)
    print("[cogat] words per term: "
          + ", ".join(f"{k}:{v}" for k, v in sorted(wc.items())))
    print("[cogat] examples: " + ", ".join(uniq[:8]))


if __name__ == "__main__":
    main()
