"""Free-text drink search: "something fruity and light with gin, no egg".

The query is turned into filters (ingredients to include or avoid, flavors,
strength) and the drinks are then ranked by the app's own data, so every
result is a real recipe.

If ANTHROPIC_API_KEY is set, Claude reads the query, which handles loose
phrasing ("a summery tiki thing", "like a negroni but less bitter").
Without a key, or if the call fails, a keyword parser is used instead.
"""
import logging
import os
import re

from src.utils.canonical import _plain, expand
from src.utils.suggest import _drink_result, _weighted, engine, flavor_probabilities

logger = logging.getLogger(__name__)

MODEL = os.environ.get('ANTHROPIC_MODEL', 'claude-haiku-5-5')
MAX_RESULTS = 20

FLAVOR_WORDS = {
    'sweet': 'sweet', 'dessert': 'sweet', 'sugary': 'sweet',
    'sour': 'sour', 'tart': 'sour', 'citrusy': 'sour', 'zesty': 'sour', 'tangy': 'sour',
    'bitter': 'bitter', 'aperitivo': 'bitter',
    'spicy': 'spicy', 'hot': 'spicy', 'warming': 'spicy', 'gingery': 'spicy',
    'herbal': 'herbal', 'minty': 'herbal', 'fresh': 'herbal', 'botanical': 'herbal',
    'savory': 'savory', 'savoury': 'savory', 'salty': 'savory', 'smoky': 'savory',
    'fruity': 'fruity', 'tropical': 'fruity', 'juicy': 'fruity', 'berry': 'fruity', 'summery': 'fruity',
    'creamy': 'creamy', 'rich': 'creamy', 'silky': 'creamy', 'frothy': 'creamy',
}
STRENGTH_WORDS = {
    'strong': 'strong', 'boozy': 'strong', 'stiff': 'strong', 'stirred': 'strong', 'spirit-forward': 'strong',
    'light': 'light', 'refreshing': 'light', 'easy': 'light', 'low': 'light', 'long': 'light',
    'sessionable': 'light', 'tall': 'light', 'fizzy': 'light', 'bubbly': 'light',
    'lighter': 'light', 'weaker': 'light', 'stronger': 'strong',
}
# Words that point at ingredients without requiring them: they add a bonus.
HINT_WORDS = {
    'tropical': {'pineapple juice', 'pineapple', 'passion fruit juice', 'passion fruit syrup', 'mango puree',
                 'coconut rum', 'cream of coconut', 'guava juice', 'orgeat syrup', 'falernum'},
    'tiki': {'pineapple juice', 'orgeat syrup', 'falernum', 'passion fruit syrup', 'dark rum', 'aged rum',
             'allspice dram', 'overproof rum'},
    'smoky': {'mezcal', 'peated scotch whisky'},
    'minty': {'mint leaves', 'white creme de menthe'},
    'chocolate': {'dark creme de cacao', 'white creme de cacao', 'chocolate bitters'},
    'berry': {'raspberries', 'strawberries', 'blackberries', 'blueberries', 'raspberry liqueur',
              'creme de cassis', 'blackberry liqueur'},
    'fizzy': {'soda water', 'sparkling wine', 'tonic water', 'ginger beer'},
    'bubbly': {'sparkling wine'},
}
NEGATIONS = r"(?:no|without|not|except|avoid|hate|allergic to|nothing with)"
STOPWORDS = set("a an and or the with something some drink drinks cocktail cocktails i want like "
                "me for please make can you give that is but more less very really kind of "
                "made using use any have got".split())

# Long, non-alcoholic fillers make a drink light; their absence (with no citrus
# or dairy either) means a spirit-forward, strong drink.
LONG_MIXERS = {
    'soda water', 'tonic water', 'ginger beer', 'ginger ale', 'cola', 'lemonade', 'sparkling wine',
    'beer or cider', 'grapefruit soda', 'bitter lemon', 'cream soda', 'coconut water', 'tea',
    'orange juice', 'pineapple juice', 'cranberry juice', 'apple juice', 'grapefruit juice',
    'tomato juice', 'pomegranate juice', 'passion fruit juice', 'pear juice', 'mandarin juice',
    'guava juice', 'blood orange juice',
}
SOFTENERS = {'lemon juice', 'lime juice', 'cream', 'egg white', 'egg yolk', 'whole egg',
             'cream of coconut', 'coconut milk', 'ice cream', 'milk', 'coffee'}


def drink_strength(ingredients):
    s = set(ingredients)
    if s & LONG_MIXERS:
        return 'light'
    if s & SOFTENERS:
        return 'medium'
    return 'strong'


# --- parsing -----------------------------------------------------------------

def _match_ingredient(phrase):
    """Return a known ingredient for a phrase, or None. No fuzzy guessing here.

    Several words must be a known name or alias; the looser naming rules are only
    applied to single words, so "refreshing tequila cocktail" doesn't swallow "tequila".
    """
    plain = _plain(phrase)
    if (not plain or plain in STOPWORDS or plain in FLAVOR_WORDS or plain in STRENGTH_WORDS
            or plain in HINT_WORDS):
        return None
    std, _, kind = engine.resolve(plain)
    if kind == 'exact' or (kind == 'alias' and (' ' not in plain or plain in engine.aliases)):
        return std
    if kind == 'brand' and plain not in dict(_drink_name_index()):
        return std
    return None


_drink_names = None


def _drink_name_index():
    """Base drink names ("negroni", "moscow mule") -> ingredients, longest names first."""
    global _drink_names
    engine.ensure_loaded()
    if _drink_names is None and engine.drinks_data:
        index = {}
        for d in sorted(engine.drinks_data, key=lambda d: len(d['name'])):
            base = re.sub(r"\s*\([^)]*\)|\s+cocktail$|^the\s+", "", d['name']).strip()
            if (len(base) >= 4 and base not in index and base not in engine.all_ingredients
                    and base not in STOPWORDS and base not in FLAVOR_WORDS and base not in STRENGTH_WORDS):
                index[base] = d['ingredients']
        _drink_names = sorted(index.items(), key=lambda kv: -len(kv[0]))
    return _drink_names or []


def _find_drink_reference(text):
    """If the query names a known drink ("like a negroni"), return (name, ingredients)."""
    for base, ingredients in _drink_name_index():
        if base in text and re.search(rf"(?<![a-z]){re.escape(base)}(?![a-z])", text):
            return base, ingredients
    return None, []


def _find_ingredients(text):
    """Greedy longest-phrase scan (up to 4 words) for ingredient names."""
    words = re.findall(r"[a-z0-9'&-]+", text)
    found, i = [], 0
    while i < len(words):
        for size in (4, 3, 2, 1):
            phrase = ' '.join(words[i:i + size])
            if len(words[i:i + size]) < size:
                continue
            std = _match_ingredient(phrase)
            if std:
                if std not in found:
                    found.append(std)
                i += size
                break
        else:
            i += 1
    return found


def parse_locally(query):
    text = _plain(query)
    exclude = []
    for m in re.finditer(NEGATIONS + r"\s+([a-z0-9'& -]+?)(?=,|\.|;|\band\b|\bbut\b|\bwith\b|$)", text):
        exclude += _find_ingredients(m.group(1))
    text_wo_neg = re.sub(NEGATIONS + r"\s+([a-z0-9'& -]+?)(?=,|\.|;|\band\b|\bbut\b|\bwith\b|$)", ' ', text)

    words = re.findall(r"[a-z-]+", text_wo_neg)
    flavors = sorted({FLAVOR_WORDS[w] for w in words if w in FLAVOR_WORDS})
    strengths = [STRENGTH_WORDS[w] for w in words if w in STRENGTH_WORDS]
    hints = sorted({i for w in words if w in HINT_WORDS for i in HINT_WORDS[w]})
    like, like_ingredients = _find_drink_reference(text_wo_neg)
    if like:
        text_wo_neg = text_wo_neg.replace(like, ' ')
    include = []
    for i in like_ingredients + _find_ingredients(text_wo_neg):
        if i not in exclude and i not in include:
            include.append(i)
    return {
        'include': include,
        'exclude': exclude,
        'flavors': flavors,
        'strength': strengths[0] if strengths else 'any',
        'hints': hints,
        'like': like,
        'source': 'keywords',
    }


def parse_with_llm(query):
    """Ask Claude to turn the query into filters. Returns None if unavailable."""
    if not os.environ.get('ANTHROPIC_API_KEY'):
        return None
    try:
        import anthropic
    except ImportError:
        return None

    tool = {
        'name': 'set_filters',
        'description': 'Filters for searching a cocktail database.',
        'input_schema': {
            'type': 'object',
            'properties': {
                'include': {'type': 'array', 'items': {'type': 'string'},
                            'description': 'Ingredients the drink should contain, using names from the list.'},
                'exclude': {'type': 'array', 'items': {'type': 'string'},
                            'description': 'Ingredients to avoid, using names from the list.'},
                'flavors': {'type': 'array', 'items': {'type': 'string', 'enum': sorted(engine.flavor_map)}},
                'strength': {'type': 'string', 'enum': ['light', 'medium', 'strong', 'any']},
                'hints': {'type': 'array', 'items': {'type': 'string'},
                          'description': 'Nice-to-have ingredients that fit the mood (e.g. tropical -> pineapple juice).'},
            },
            'required': ['include', 'exclude', 'flavors', 'strength'],
        },
    }
    system = (
        "You turn a request for a cocktail into search filters. Use only ingredient names "
        "from this list, picking the closest one (e.g. 'Cointreau' -> 'orange liqueur'). "
        "If they name a classic drink, include its key ingredients. Leave a field empty "
        "when the request says nothing about it.\n\nIngredients: " + ', '.join(engine.vocab_list)
    )
    try:
        client = anthropic.Anthropic(timeout=15.0)
        msg = client.messages.create(
            model=MODEL,
            max_tokens=400,
            system=system,
            tools=[tool],
            tool_choice={'type': 'tool', 'name': 'set_filters'},
            messages=[{'role': 'user', 'content': query}],
        )
        args = next(b.input for b in msg.content if getattr(b, 'type', '') == 'tool_use')
    except Exception as e:
        logger.warning(f"LLM parse failed, falling back to keywords: {e}")
        return None

    def known(names):
        out = []
        for n in names or []:
            std, _, kind = engine.resolve(n)
            if kind != 'unknown' and std not in out:
                out.append(std)
        return out

    flavors = [f for f in args.get('flavors', []) if f in engine.flavor_map]
    strength = args.get('strength') if args.get('strength') in ('light', 'medium', 'strong') else 'any'
    exclude = known(args.get('exclude'))
    return {
        'include': [i for i in known(args.get('include')) if i not in exclude],
        'exclude': exclude,
        'flavors': flavors,
        'strength': strength,
        'hints': [i for i in known(args.get('hints')) if i not in exclude],
        'like': None,
        'source': 'llm',
    }


# --- ranking -------------------------------------------------------------------

def rank(filters):
    engine.ensure_loaded()
    include = list(filters['include'])
    exclude = expand(filters['exclude'])
    include_sets = {i: expand([i]) for i in include}
    flavors, strength = filters['flavors'], filters['strength']
    hints = expand(filters.get('hints') or [])
    flavor_members = {i for f in flavors for i in engine.flavor_map.get(f, [])}

    parts = []
    if include:
        parts.append(0.6)
    if flavors:
        parts.append(0.25)
    if strength != 'any':
        parts.append(0.15)
    if hints:
        parts.append(0.2)
    if not parts:
        return []
    norm = sum(parts)

    scored = []
    for idx, drink in enumerate(engine.drinks_data):
        d = drink['norm_set']
        if d & exclude:
            continue
        score = 0.0
        if include:
            covered = [i for i in include if d & include_sets[i]]
            if not covered:
                continue
            score += 0.6 * _weighted(covered) / _weighted(include)
        hits = len(d & flavor_members)
        if flavors:
            # Share of the drink that tastes that way, and enough of it to notice.
            profile = flavor_probabilities(drink['ingredients'])
            share = min(1.0, sum(profile.get(f, 0) for f in flavors) * 1.5)
            score += 0.25 * (0.5 * share + 0.5 * min(1.0, hits / 3))
        if strength != 'any':
            score += 0.15 * (drink_strength(drink['ingredients']) == strength)
        if hints:
            score += 0.2 * min(1.0, len(d & hints) / 2)
        if filters.get('like') and drink['name'].startswith(filters['like']):
            continue  # don't suggest the drink they compared against
        # Ties: more flavor/hint hits first, then simpler recipes, then by name.
        scored.append((-round(score / norm, 4), -hits, -len(d & hints), len(d), drink['name'], idx))
    scored.sort()

    results = []
    for neg_score, _, _, _, _, idx in scored[:MAX_RESULTS]:
        score = -neg_score
        r = _drink_result(idx, include, similarity=score)
        r['missing_ingredients'] = None  # we don't know the user's bar here
        r['missing_count'] = None
        r['strength'] = drink_strength(r['ingredients'])
        results.append(r)
    return results


def search_by_description(query):
    engine.ensure_loaded()
    filters = parse_with_llm(query) or parse_locally(query)
    return {'filters': filters, 'similar_drinks': rank(filters)}
