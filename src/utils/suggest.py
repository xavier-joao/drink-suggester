"""Drink matching engine.

Ingredients are compared by their standard names (see canonical.py). Each
ingredient is weighted by how rare it is across all drinks (IDF), so sharing
green Chartreuse with a drink says much more than sharing lime juice.
"""
import json
import logging
import math
import os
import re
from collections import defaultdict

from rapidfuzz import fuzz, process

from collections import Counter

from src.utils.canonical import FAMILIES, USER_ALIASES, _plain, canonical, expand

AUTOCORRECT_THRESHOLD = 75   # rapidfuzz ratio needed to fix a typo
MIN_SIMILARITY = 0.3         # results below this are not shown
MAX_RESULTS = 30

logger = logging.getLogger(__name__)


class DrinkRecommender:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialized = False
        return cls._instance

    def __init__(self):
        if self.initialized:
            return
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.flavor_map = {}
        self.drinks_data = []
        self.all_ingredients = set()
        self.inverted_index = {}
        self.idf = {}
        self.vocab_list = []
        self.aliases = {}
        self.initialized = False

    def ensure_loaded(self):
        if self.initialized:
            return
        self.flavor_map = self._load_json('flavor_map.json')
        self.aliases = self._load_json('ingredient_aliases.json')
        self.aliases.update(USER_ALIASES)
        self.drinks_data = self._load_drinks_from_db()

        self.inverted_index = defaultdict(set)
        for idx, drink in enumerate(self.drinks_data):
            drink['norm_set'] = set(drink['ingredients'])
            for ing in drink['norm_set']:
                self.inverted_index[ing].add(idx)
        self.all_ingredients = set(self.inverted_index)
        n = max(len(self.drinks_data), 1)
        self.idf = {ing: math.log(n / len(ids)) + 0.1 for ing, ids in self.inverted_index.items()}
        self.vocab_list = sorted(self.all_ingredients)
        self.aliases = {k: v for k, v in self.aliases.items() if v in self.all_ingredients}
        self._alias_keys = list(self.aliases)
        self.initialized = True

    def _load_json(self, filename):
        path = os.path.join(self.script_dir, '..', 'database', filename)
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def _load_drinks_from_db(self):
        from src.models import Drink
        try:
            return [{
                'name': d.name,
                'ingredients': [i.strip() for i in d.ingredients.split(',') if i.strip()],
                'recipe': d.recipe or '',
                'garnish': d.garnish or '',
                'glass': d.glass or '',
            } for d in Drink.query.all()]
        except Exception as e:
            logger.error(f"Could not load drinks: {e}")
            return []

    def weight(self, ing):
        if ing in self.idf:
            return self.idf[ing]
        members = [self.idf[m] for m in FAMILIES.get(ing, ()) if m in self.idf]
        return min(members) if members else max(self.idf.values(), default=1.0)

    def resolve(self, raw):
        """Map what a user typed to a known ingredient.

        Returns (standard_name, score, kind): kind is 'exact', 'alias' (a brand or
        synonym, e.g. "cointreau"), 'brand' (a word found inside known brand names,
        e.g. "tanqueray"), 'typo' (fuzzy fix) or 'unknown'.
        """
        self.ensure_loaded()
        plain = _plain(raw)
        if plain in self.all_ingredients or plain in FAMILIES:
            return plain, 100, 'exact'
        if plain in self.aliases:
            return self.aliases[plain], 95, 'alias'
        std = canonical(raw)
        if std in self.all_ingredients:
            return std, 95, 'alias'
        # A bare brand ("tanqueray") that appears inside known names ("tanqueray no. ten gin")
        if len(plain) >= 4:
            votes = Counter(v for k, v in self.aliases.items() if re.search(rf"\b{re.escape(plain)}\b", k))
            if votes:
                std, n = votes.most_common(1)[0]
                if n / sum(votes.values()) >= 0.66:
                    return std, 95, 'brand'
        hit = process.extractOne(plain, self.vocab_list, scorer=fuzz.ratio,
                                 score_cutoff=AUTOCORRECT_THRESHOLD)
        if hit:
            return hit[0], round(hit[1]), 'typo'
        hit = process.extractOne(plain, self._alias_keys, scorer=fuzz.ratio,
                                 score_cutoff=AUTOCORRECT_THRESHOLD + 5)
        if hit:
            return self.aliases[hit[0]], round(hit[1]), 'typo'
        return plain, 0, 'unknown'


engine = DrinkRecommender()


def resolve_user_ingredients(user_ingredients):
    """Standardize user input. Returns (names, typed_by_name, scores, corrections)."""
    engine.ensure_loaded()
    names, typed, scores, corrections = [], {}, {}, []
    for raw in user_ingredients:
        std, score, kind = engine.resolve(raw)
        if not std or std in names:
            continue
        names.append(std)
        typed[std] = raw
        scores[std] = score
        if kind == 'typo':
            corrections.append({'original': raw, 'corrected': std, 'score': score})
    return names, typed, scores, corrections


def _weighted(items):
    return sum(engine.weight(i) for i in items)


def _source(ing, user_names):
    """Which of the user's ingredients covers a drink ingredient (directly or by family)."""
    if ing in user_names:
        return ing
    for u in user_names:
        if ing in expand([u]):
            return u
    return None


def _drink_result(idx, user_names, typed=None, scores=None, similarity=1.0):
    drink = engine.drinks_data[idx]
    user_set = expand(user_names)
    have = [i for i in drink['ingredients'] if i in user_set]
    missing = [i for i in drink['ingredients'] if i not in user_set]
    matches = []
    for ing in have:
        src = _source(ing, user_names) or ing
        raw = (typed or {}).get(src, src)
        score = (scores or {}).get(src, 100)
        matches.append({
            'user_ingredient': raw,
            'matched_ingredient': ing,
            'original_user_ingredient': None,
            'score': score,
        })
    return {
        'name': drink['name'],
        'ingredients': drink['ingredients'],
        'similarity': round(similarity, 4),
        'ingredient_matches': matches,
        'missing_ingredients': missing,
        'missing_count': len(missing),
        'recipe': drink['recipe'],
        'garnish': drink['garnish'],
        'glass': drink['glass'],
        'flavors': flavor_probabilities(drink['ingredients']),
    }


def _candidates(user_names):
    ids = set()
    for ing in expand(user_names):
        ids |= engine.inverted_index.get(ing, set())
    return ids


def _summary(results):
    return {
        'can_make': sum(1 for r in results if r['missing_count'] == 0),
        'missing_one': sum(1 for r in results if r['missing_count'] == 1),
    }


def get_drink_recommendations(user_ingredients):
    """Rank drinks by how much of each drink you have and how much of your bar it uses."""
    engine.ensure_loaded()
    names, typed, scores, corrections = resolve_user_ingredients(user_ingredients)
    user_set = expand(names)
    user_weight = _weighted(names) or 1.0

    scored = []
    for idx in _candidates(names):
        d = engine.drinks_data[idx]['norm_set']
        have = d & user_set
        used = {_source(i, names) for i in have}
        coverage = _weighted(have) / (_weighted(d) or 1.0)   # how much of the drink you have
        use = _weighted(used) / user_weight                   # how much of your bar it uses
        similarity = 0.75 * coverage + 0.25 * use
        if similarity >= MIN_SIMILARITY:
            scored.append((similarity, -len(d - user_set), idx))
    scored.sort(reverse=True)

    results = [_drink_result(idx, names, typed, scores, sim)
               for sim, _, idx in scored[:MAX_RESULTS]]
    return {
        'similar_drinks': results,
        'summary': _summary(results),
        'best_guess': names,
        'corrections': corrections,
    }


def get_exact_match_drinks(user_ingredients):
    """Drinks you can make with nothing but what you listed."""
    engine.ensure_loaded()
    names, typed, scores, corrections = resolve_user_ingredients(user_ingredients)
    user_set = expand(names)
    ids = [idx for idx in _candidates(names)
           if engine.drinks_data[idx]['norm_set'] <= user_set]
    ids.sort(key=lambda i: (-len(engine.drinks_data[i]['norm_set']),
                            -_weighted(engine.drinks_data[i]['norm_set'])))
    results = [_drink_result(idx, names, typed, scores,
                             len(engine.drinks_data[idx]['norm_set']) / max(len(names), 1))
               for idx in ids]
    return {
        'similar_drinks': results,
        'summary': _summary(results),
        'best_guess': names,
        'corrections': corrections,
    }


def suggest_next_ingredient(current_ingredients, top_n=5):
    """Rank ingredients by how many new drinks they would let you make.

    Adding X counts fully for every drink where X is the only thing missing;
    drinks that would then be one or two ingredients away only break ties.
    """
    engine.ensure_loaded()
    names, typed, scores, _ = resolve_user_ingredients(current_ingredients)
    user_set = expand(names)

    unlocks = defaultdict(list)
    near = defaultdict(float)
    near_ids = defaultdict(list)
    for idx in _candidates(names):
        missing = engine.drinks_data[idx]['norm_set'] - user_set
        if len(missing) == 1:
            unlocks[next(iter(missing))].append(idx)
        elif len(missing) in (2, 3):
            share = 0.35 if len(missing) == 2 else 0.1
            for ing in missing:
                near[ing] += share
                near_ids[ing].append(idx)

    # Drinks you could make right away count most; near misses break ties.
    raw = {ing: len(unlocks.get(ing, [])) + 0.1 * near.get(ing, 0.0)
           for ing in set(unlocks) | set(near)}
    if not raw:
        return []
    top = max(raw.values())
    ranked = sorted(raw, key=lambda i: raw[i], reverse=True)[:top_n]

    results = []
    for ing in ranked:
        ids = unlocks.get(ing) or near_ids.get(ing, [])
        with_it = names + [ing]
        example = [_drink_result(idx, with_it, typed, scores,
                                 _weighted(engine.drinks_data[idx]['norm_set'] & expand(with_it))
                                 / (_weighted(engine.drinks_data[idx]['norm_set']) or 1.0))
                   for idx in ids[:5]]
        for drink in example:
            for m in drink['ingredient_matches']:
                if m['matched_ingredient'] == ing:
                    m['original_user_ingredient'] = '(Suggested)'
        results.append({
            'ingredient': ing,
            'score': round(raw[ing] / top, 2),
            'unlocks': len(unlocks.get(ing, [])),
            'matching_drinks': example,
        })
    return results


def flavor_probabilities(ingredients):
    engine.ensure_loaded()
    counts = {flavor: 0 for flavor in engine.flavor_map}
    for ing in ingredients:
        for flavor, members in engine.flavor_map.items():
            if ing in members:
                counts[flavor] += 1
    total = sum(counts.values())
    if total == 0:
        return {flavor: 0.0 for flavor in engine.flavor_map}
    return {flavor: round(c / total, 3) for flavor, c in counts.items()}
