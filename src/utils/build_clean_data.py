"""Build src/database/drinks_clean.csv, the dataset the app loads.

For every drink in drinks_list.csv, find its original recipe in
drinks_list_full.csv (the Difford's Guide data from erwanlc/cocktails_recipe)
and rebuild the ingredient list from it with the standard names in
canonical.py. This fixes ingredients the earlier simplification added or
mislabelled (for example "amaro liqueur" in about 1,500 drinks).

drinks_list_full.csv was merged on name, so drinks that share a name got every
recipe with that name. The right original is the one whose ingredients overlap
most with the simplified row.

Run from the repository root:  python -m src.utils.build_clean_data
"""
import ast
import os

import json

import pandas as pd

from src.utils.canonical import _plain, canonical, canonical_list

HERE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(HERE, "..", "database")
MIN_OVERLAP = 0.3


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def build():
    simple = pd.read_csv(os.path.join(DB_DIR, "drinks_list.csv"))
    full = pd.read_csv(os.path.join(DB_DIR, "drinks_list_full.csv"))
    full = full.dropna(subset=["ingredients"]).drop_duplicates(subset=["name", "ingredients"])

    originals = {}
    for _, row in full.iterrows():
        names = [n for _, n in ast.literal_eval(row["ingredients"])]
        originals.setdefault(row["name"], []).append({
            "ingredients": canonical_list(names),
            "recipe": _text(row["recipe"]),
            "garnish": _text(row["garnish"]),
            "glass": _text(row["glass"]),
        })

    rows, from_original = [], 0
    for _, row in simple.iterrows():
        adapted = canonical_list(row["ingredients"].split(", "))
        # "amaro" in the simplified data is unreliable, so leave it out when matching.
        probe = [i for i in adapted if i != "amaro"] or adapted
        best, best_score = None, 0.0
        for cand in originals.get(row["name"], []):
            score = _jaccard(probe, cand["ingredients"])
            if score > best_score:
                best, best_score = cand, score
        if best and best_score >= MIN_OVERLAP and best["ingredients"]:
            from_original += 1
            rows.append({"name": row["name"], **best})
        elif adapted:
            rows.append({"name": row["name"], "ingredients": adapted,
                         "recipe": "", "garnish": "", "glass": ""})

    df = pd.DataFrame(rows)
    df["key"] = df["ingredients"].apply(lambda l: ", ".join(sorted(l)))
    df = df.drop_duplicates(subset=["name", "key"])
    variant = df.groupby("name").cumcount()
    df.loc[variant > 0, "name"] = df.loc[variant > 0, "name"] + " (" + (variant[variant > 0] + 1).astype(str) + ")"
    df["ingredients"] = df["ingredients"].apply(", ".join)
    df = df.drop(columns="key").sort_values("name")

    # Every original spelling (brands included) -> standard name, so the app can
    # resolve what people type ("tanqueray", "kahlua") without loading the big CSV.
    vocab = {i for l in df["ingredients"] for i in l.split(", ")}
    aliases = {}
    for value in full["ingredients"]:
        for _, raw in ast.literal_eval(value):
            plain, std = _plain(raw), canonical(raw)
            if std in vocab and plain != std and len(plain) <= 40:
                aliases[plain] = std
    with open(os.path.join(DB_DIR, "ingredient_aliases.json"), "w") as f:
        json.dump(dict(sorted(aliases.items())), f, indent=0, ensure_ascii=False)

    out = os.path.join(DB_DIR, "drinks_clean.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} drinks ({from_original} rebuilt from the original recipe), "
          f"{len(vocab)} distinct ingredients, {len(aliases)} aliases -> {out}")


if __name__ == "__main__":
    build()
