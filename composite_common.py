"""Shared loading of the questionnaire score tables.

Every script here reads quick_number_check's per_response.csv (or
eq_quick_check's RSA csv). Those files are written by code I did not write and
have not modified, so column names are resolved by alias rather than assumed,
and any mismatch fails loudly instead of silently producing an empty frame.

Scoring conventions are inherited unchanged from the quick-check scripts:
a SCORE is a reply that contained a number, a NULL is a reply that did not, and
the two are never merged. Rows whose score is missing are dropped from score
analyses and counted separately.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ALIASES = {
    "instrument": ["instrument_key", "instrument"],
    "map": ["map", "map_name", "adapter"],
    "item": ["item", "item_index", "question"],
    "score": ["score", "eq_points", "value"],
    "temperature": ["temperature", "temp"],
    "flag": ["flag", "status", "note"],
    "rep": ["rep", "replicate", "rep_index"],
    # Carried through so it can be used as a covariate (response length).
    "answer_chars": ["answer_chars", "response_chars", "length"],
}


def resolve(df: pd.DataFrame, want: str) -> str | None:
    for cand in ALIASES.get(want, [want]):
        if cand in df.columns:
            return cand
    return None


def safe_name(term: str) -> str:
    """train_shard.py's naming: every non-alphanumeric becomes an underscore."""
    return re.sub(r"[^A-Za-z0-9]", "_", term).strip("_")


def normalise_map_name(name: str) -> str:
    """Reduce a run_eval condition label to the bare map name.

    The harness records conditions in their discovered form, which is the
    adapter's path relative to the adapter root:

        'adapter_v2_depression/depression'  ->  'depression'
        'adapter_v2_focused_attention/focused_attention'
                                            ->  'focused_attention'
        'base'                              ->  'base'

    Everything downstream -- the .nii filenames, --pairs, --map-names -- uses the
    bare form, so without this the join silently finds nothing and reports maps
    as absent when they are present under a different spelling.
    """
    s = str(name).strip()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    s = re.sub(r"^adapter_v2_", "", s)
    return safe_name(s)


def load_scores(path: str | Path, instrument: str,
                temperature: float | None = None,
                drop_flagged: bool = False) -> pd.DataFrame:
    """Per-item rows for one instrument, with columns map/item/score/rep."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    cols = {w: resolve(df, w) for w in ALIASES}
    missing = [w for w in ("map", "item", "score", "instrument") if not cols[w]]
    if missing:
        raise SystemExit(
            f"{path}: no column maps to {missing}. Present: {list(df.columns)}")

    # Build a fresh frame instead of renaming in place. eq_quick_check's CSV
    # carries BOTH 'instrument_key' and 'instrument', so renaming one onto the
    # other produced duplicate column labels, and boolean indexing on a frame
    # with duplicate labels raises "cannot reindex on an axis with duplicate
    # labels". Selecting explicitly cannot collide.
    out = pd.DataFrame(index=df.index)
    for want, col in cols.items():
        if col is not None and col in df.columns:  # noqa: PLR2004
            v = df[col]
            if isinstance(v, pd.DataFrame):      # duplicated source column
                v = v.iloc[:, 0]
            out[want] = v
    df = out

    df = df[df["instrument"].astype(str) == instrument].copy()
    if df.empty:
        raise SystemExit(f"{path}: no rows with instrument == {instrument!r}")

    if temperature is not None:
        if "temperature" not in df.columns:
            raise SystemExit(f"{path}: --temperature given but no such column")
        df = df[np.isclose(df["temperature"].astype(float), temperature)].copy()
        if df.empty:
            raise SystemExit(f"{path}: no rows at temperature={temperature}")

    if drop_flagged and "flag" in df.columns:
        df = df[df["flag"].fillna("") == ""]

    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    if "rep" not in df.columns:
        df["rep"] = 0

    raw = df["map"].astype(str)
    df["map_raw"] = raw
    df["map"] = raw.map(normalise_map_name)
    n_changed = int((df["map"] != raw).sum())
    if n_changed:
        ex = df.loc[df["map"] != raw, ["map_raw", "map"]].drop_duplicates().head(3)
        print(f"[names] normalised {df['map'].nunique()} condition labels to "
              f"bare map names, e.g. "
              + ", ".join(f"{a} -> {b}" for a, b in ex.values))
    return df


def administration_totals(df: pd.DataFrame, require_complete: bool = False,
                          mode: str = "mean_item", min_items: int = 1
                          ) -> pd.DataFrame:
    """One row per (map, rep): a score on a scale that survives non-response.

    This matters more than it looks. About a quarter of item replies in these
    runs contain no parseable number, and non-response is not uniform across
    maps. Three consequences:

      A SUMMED total over a subset of items sits on a shorter scale than one
      summed over all items, so totals are not comparable across
      administrations unless every item is answered.

      Requiring completeness is not the safe default here: at 26% item-level
      non-response, only about 0.74**8 = 9% of eight-item administrations are
      complete, and those 9% are a selected sample, not a random one.

      So the default is mode='mean_item': the mean score over the items that
      WERE answered, which stays on the instrument's own 0-3 scale regardless of
      how many items that was. It is not assumption-free either -- it assumes
      the answered items are representative of the unanswered ones -- but it
      uses the data rather than discarding nine tenths of it.

    mode:
        'mean_item'      mean over answered items, on the 0-3 item scale.
        'total'          sum over answered items. Only comparable when every
                         administration answered the same number of items, so
                         pair it with require_complete=True.
        'scaled_total'   mean over answered items, multiplied back up by the
                         instrument's full item count. Same ordering as
                         mean_item, on the familiar total scale.

    Either way n_scored and answer_rate are returned, so the non-response can be
    inspected, used as an exclusion, or reported. It is an outcome in its own
    right, not just missingness.
    """
    full = int(df["item"].nunique())
    g = df.groupby(["map", "rep"])["score"]
    out = pd.DataFrame({"sum_scored": g.sum(min_count=1),
                        "n_scored": g.count(),
                        "mean_item": g.mean()}).reset_index()
    if "answer_chars" in df.columns:
        ac = df.groupby(["map", "rep"])["answer_chars"].mean()
        out = out.merge(ac.rename("answer_chars"), on=["map", "rep"],
                        how="left")
    out["n_items"] = full
    out["answer_rate"] = out["n_scored"] / full
    out["complete"] = out["n_scored"] == full

    if mode == "total":
        out["total"] = out["sum_scored"]
    elif mode == "scaled_total":
        out["total"] = out["mean_item"] * full
    elif mode == "mean_item":
        out["total"] = out["mean_item"]
    else:
        raise SystemExit(f"unknown mode {mode!r}")

    n_before = len(out)
    if require_complete:
        out = out[out["complete"]].copy()
    out = out[out["n_scored"] >= min_items].copy()
    out = out[out["total"].notna()].copy()
    if out.empty:
        raise SystemExit(
            f"no usable administrations of {n_before} (mode={mode}, "
            f"require_complete={require_complete}, min_items={min_items})")

    frac = len(out) / n_before if n_before else 0
    print(f"[scores] mode={mode}: {len(out)} of {n_before} administrations "
          f"kept ({frac:.1%}); mean answer rate "
          f"{out['answer_rate'].mean():.1%}, "
          f"{int(out['complete'].sum())} complete")
    if frac < 0.5 and require_complete:
        print("[scores] WARNING: most administrations were discarded. The "
              "survivors are those that answered every item, which is a "
              "selected sample, not a random one.")
    return out


def residualise_on(totals: pd.DataFrame, covariate: str,
                   score_col: str = "total") -> pd.DataFrame:
    """Replace the score with its residual on a covariate, pooled across maps.

    The mean is added back so the residualised score stays on a readable scale
    and a baseline comparison still means what it did. Pooling the regression
    across all administrations, rather than fitting it within each map, is
    deliberate: a within-map fit would absorb genuine between-map differences
    into the covariate and remove the effect being measured.

    Reported alongside, never silently: the raw score is kept as
    <score_col>_raw and the fitted slope is printed, because a covariate that
    explains most of the variance changes what the analysis is about.
    """
    out = totals.copy()
    if covariate not in out.columns:
        raise SystemExit(
            f"covariate {covariate!r} not in the data. Available numeric "
            f"columns: {[c for c in out.columns if out[c].dtype.kind in 'fi']}")
    y = out[score_col].to_numpy(float)
    x = out[covariate].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10 or np.std(x[ok]) == 0:
        print(f"[covariate] {covariate}: not enough variation, left alone")
        return out
    b = np.polyfit(x[ok], y[ok], 1)
    r = float(np.corrcoef(x[ok], y[ok])[0, 1])
    out[f"{score_col}_raw"] = out[score_col]
    out[score_col] = y - np.polyval(b, x) + np.nanmean(y[ok])
    print(f"[covariate] {covariate}: slope {b[0]:+.5f} per unit, "
          f"r = {r:+.3f} (r2 = {r ** 2:.3f}); score residualised and recentred")
    return out


def map_means(totals: pd.DataFrame) -> pd.DataFrame:
    """One row per map: mean total, sd, n, and the standard error."""
    g = totals.groupby("map")["total"]
    out = pd.DataFrame({"mean_total": g.mean(), "sd": g.std(ddof=1),
                        "n": g.size()}).reset_index()
    out["se"] = out["sd"] / np.sqrt(out["n"].clip(lower=1))
    return out.sort_values("mean_total", ascending=False).reset_index(drop=True)


def find_baseline(names, explicit: str | None = None) -> str:
    """Identify the reference condition against which scores are centred."""
    names = list(names)
    if explicit:
        if explicit not in names:
            raise SystemExit(f"baseline {explicit!r} not among the maps. "
                             f"Available: {sorted(names)[:12]}...")
        return explicit
    for pat in ("scrambled", "^base$", "no_adapter", "baseline"):
        hits = [n for n in names if re.search(pat, str(n), re.I)]
        if hits:
            return sorted(hits, key=len)[0]
    raise SystemExit(
        "no baseline found among the maps and none given. Pass --baseline "
        "explicitly: the weights are defined relative to it, so this is not a "
        "choice the code should make for you.")
