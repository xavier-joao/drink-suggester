"""Map raw ingredient names (brands, variants, user typing) to one standard name.

The same function cleans the drinks data and what users type, so "Cointreau",
"triple sec" and "orange curacao" all meet at "orange liqueur", and
"simple syrup" meets "sugar syrup". Rules are checked in order; the first hit wins.
"""
import re
import unicodedata

# Ingredients that are only dilution, garnish-level or placeholders: dropped.
DROP = re.compile(
    r"^(chilled water|water|ice|crushed ice|ice cubes?|cubed ice|hot water|boiling water|"
    r"\*?special ingredient.*|salt|sea salt|black pepper|ground black pepper)$"
)

# Producer names that only add noise in front of a generic name.
BRAND_PREFIX = re.compile(
    r"^(giffard|thomas henry|bigallet|de kuyper|luxardo|mentzendorff|monin|fee brothers|"
    r"the bitter truth|merlet|briottet|joseph cartron|marie brizard|bols|fever-tree|"
    r"britvic|schweppes|martini riserva speciale|o/purist|bepi tosolini) "
)

# (pattern, standard name). Order matters: specific before generic.
RULES = [
    # --- citrus & juices
    (r"vinegar|brine", "vinegar or brine"),
    (r"lemonade|lemon-lime soda|7-?up|sprite", "lemonade"),
    (r"sweet ?& ?sour|sour mix", "lemon juice"),
    (r"\blemon juice\b|^lemons?$|^lemon (wedges?|slices?|chunks?|oleo saccharum)$", "lemon juice"),
    (r"\blime juice\b|^limes?$|^lime (wedges?|slices?|chunks?|shell|oleo saccharum)$", "lime juice"),
    (r"lime cordial", "lime cordial"),
    (r"\bblood orange juice", "blood orange juice"),
    (r"\borange juice\b|^oranges?$", "orange juice"),
    (r"pink grapefruit juice|grapefruit juice|^grapefruit$", "grapefruit juice"),
    (r"pineapple juice", "pineapple juice"),
    (r"^pineapple\b(?!.*(syrup|liqueur|rum))", "pineapple"),
    (r"cranberry juice", "cranberry juice"),
    (r"(pressed |cloudy )?apple juice", "apple juice"),
    (r"tomato juice", "tomato juice"),
    (r"pomegranate juice", "pomegranate juice"),
    (r"passion fruit juice|passionfruit juice", "passion fruit juice"),
    (r"^passion ?fruits?$", "passion fruit"),
    (r"pear juice", "pear juice"),
    (r"peach (puree|purée|nectar)", "peach puree"),
    (r"yuzu", "yuzu juice"),
    (r"tangerine|mandarin juice|clementine", "mandarin juice"),
    (r"mango", "mango puree"),
    (r"guava", "guava juice"),
    (r"lychee|litchi", "lychee liqueur"),
    (r"orange (flower|blossom) water", "orange flower water"),
    (r"rose water", "rose water"),
    (r"soda from siphon|mineral water|soda siphon", "soda water"),
    (r"bitter lemon", "bitter lemon"),
    (r"grapefruit soda", "grapefruit soda"),
    (r"mandarine napol|citronge", "orange liqueur"),
    (r"banane|banana liqueur", "banana liqueur"),
    (r"fraise|strawberry liqueur", "strawberry liqueur"),
    (r"southern (usa-style|comfort)", "southern comfort"),
    (r"licor 43", "licor 43"),
    (r"j[aä]germeister", "jagermeister"),
    (r"vanill(e|a) (de madagascar|liqueur)", "vanilla liqueur"),
    (r"martini riserva speciale bitter|^bitter$", "campari"),
    (r"(brown|demerara|muscovado) sugar(?!.*syrup)|sweetener", "sugar"),
    (r"hot pepper sauce", "chili"),
    (r"\btea\b(?!.*liqueur)", "tea"),
    (r"grappa", "grappa"),
    (r"aquavit|akvavit", "aquavit"),
    (r"k[uü]mmel", "kummel"),
    (r"ouzo", "ouzo"),
    # --- syrups & sweeteners
    (r"grenadine", "grenadine"),
    (r"orgeat|almond syrup", "orgeat syrup"),
    (r"falernum", "falernum"),
    (r"agave (syrup|nectar)", "agave syrup"),
    (r"maple syrup", "maple syrup"),
    (r"honey (liqueur|vodka)|barenj", "honey liqueur"),
    (r"honey", "honey syrup"),
    (r"(demerara|muscovado|brown sugar|rich).*syrup", "demerara syrup"),
    (r"vanilla.*syrup", "vanilla syrup"),
    (r"ginger.*syrup", "ginger syrup"),
    (r"cinnamon.*syrup", "cinnamon syrup"),
    (r"passion ?fruit.*syrup", "passion fruit syrup"),
    (r"raspberry.*syrup", "raspberry syrup"),
    (r"elderflower (cordial|syrup)", "elderflower cordial"),
    (r"(sugar|simple|gomme|cane).*syrup|syrup.*sugar|^gomme", "sugar syrup"),
    (r"sugar cube|^sugar$|caster sugar|powdered sugar|granulated sugar|white sugar", "sugar"),
    # --- bitters
    (r"peychaud|creole(-style)? bitters", "peychaud's bitters"),
    (r"orange bitters", "orange bitters"),
    (r"(chocolate|cocoa|mole) bitters", "chocolate bitters"),
    (r"grapefruit bitters", "grapefruit bitters"),
    (r"celery bitters", "celery bitters"),
    (r"peach bitters", "peach bitters"),
    (r"(rhubarb|lavender|lemon|cherry|walnut|plum|cardamom|tiki|mint|quince|daiquiri|aromatic|angostura)?.*\bbitters\b(?!.*liqueur)", "aromatic bitters"),
    # --- aperitivo / amari
    (r"aperol", "aperol"),
    (r"campari|italian red bitter|bittersweet orange-red aperitivo|red bitter aperitivo|red aperitivo", "campari"),
    (r"fernet", "fernet"),
    (r"cynar|carciofo", "cynar"),
    (r"\bamaro\b|averna|montenegro|ramazzotti|nonino|braulio|lucano|meletti|amer picon|ciociaro", "amaro"),
    (r"suze|gentian", "gentian liqueur"),
    # --- vermouth & aromatised wine
    (r"lillet blanc|cocchi americano|americano bianco|\bkina\b", "lillet blanc"),
    (r"lillet rouge|lillet rose", "lillet rouge"),
    (r"(extra )?dry vermouth|vermouth.*dry|noilly|dolin dry", "dry vermouth"),
    (r"bianco vermouth|blanc vermouth|vermouth.*bianco|vermouth.*blanc", "bianco vermouth"),
    (r"punt e mes|antica formula|rosso|rouge|sweet vermouth|red vermouth|vermouth di torino|^vermouth$", "sweet vermouth"),
    (r"dubonnet", "dubonnet"),
    # --- sherry, port, wine
    (r"fino|manzanilla", "fino sherry"),
    (r"amontillado", "amontillado sherry"),
    (r"oloroso", "oloroso sherry"),
    (r"pedro xim|px sherry", "pedro ximenez sherry"),
    (r"sherry", "sherry"),
    (r"\bport( wine)?$|^(tawny|ruby) port", "port"),
    (r"champagne|prosecco|cava|sparkling wine|cremant|crémant|sekt|franciacorta", "sparkling wine"),
    (r"(red wine|shiraz|merlot|cabernet|claret|pinot noir|malbec|rioja|zinfandel)", "red wine"),
    (r"(white wine|sauvignon blanc|chardonnay|riesling|pinot grigio)", "white wine"),
    (r"\bsake\b", "sake"),
    (r"ginger beer", "ginger beer"),
    (r"ginger ale", "ginger ale"),
    (r"cream soda", "cream soda"),
    (r"cream liqueur|rumchata|amarula|baileys|irish cream", "cream liqueur"),
    (r"cider", "cider"),
    (r"\bbeer\b|lager|\bale\b(?!.*ginger)|stout|ipa\b", "beer"),
    # --- mixers
    (r"soda water|club soda|sparkling water|seltzer", "soda water"),
    (r"tonic", "tonic water"),
    (r"ginger beer", "ginger beer"),
    (r"ginger ale", "ginger ale"),
    (r"\bcola\b|coca-cola|coke", "cola"),
    (r"lemonade|lemon-lime soda|7-?up|sprite", "lemonade"),
    (r"coconut water", "coconut water"),
    (r"cream of coconut|coconut cream", "cream of coconut"),
    (r"coconut milk", "coconut milk"),
    # --- liqueurs (before base spirits so "cherry brandy liqueur" is not brandy)
    (r"blue cura[cç]ao", "blue curacao"),
    (r"triple sec|cointreau|cura[cç]ao|grand marnier|orange liqueur|combier", "orange liqueur"),
    (r"maraschino liqueur|luxardo maraschino|maraska", "maraschino liqueur"),
    (r"maraschino (cherr|syrup)", "maraschino cherry"),
    (r"st-?germain|elderflower liqueur", "elderflower liqueur"),
    (r"kahl[uú]a|coffee liqueur|mr black|tia maria|espresso liqueur", "coffee liqueur"),
    (r"cherry heering|cherry brandy|cherry liqueur|kirsch", "cherry liqueur"),
    (r"green chartreuse", "green chartreuse"),
    (r"yellow chartreuse", "yellow chartreuse"),
    (r"chartreuse", "green chartreuse"),
    (r"b[ée]n[ée]dictine", "benedictine"),
    (r"drambuie", "drambuie"),
    (r"amaretto|disaronno", "amaretto"),
    (r"galliano", "galliano"),
    (r"strega", "strega"),
    (r"frangelico|hazelnut liqueur", "hazelnut liqueur"),
    (r"absinthe|pastis|pernod|ricard|\banis\b|anisette", "absinthe"),
    (r"sambuca", "sambuca"),
    (r"cr[eè]me de cassis|blackcurrant liqueur|cassis", "creme de cassis"),
    (r"cr[eè]me de m[uû]re|blackberry liqueur", "blackberry liqueur"),
    (r"chambord|framboise|raspberry liqueur", "raspberry liqueur"),
    (r"(white|blanc) cr[eè]me de cacao|cr[eè]me de cacao.*(white|blanc)", "white creme de cacao"),
    (r"cr[eè]me de cacao|chocolate liqueur|cacao liqueur", "dark creme de cacao"),
    (r"cr[eè]me de menthe.*green|green cr[eè]me de menthe", "green creme de menthe"),
    (r"cr[eè]me de menthe|peppermint liqueur|peppermint schnapps", "white creme de menthe"),
    (r"cr[eè]me de violette|violet liqueur", "creme de violette"),
    (r"cr[eè]me de p[eê]che|peach (liqueur|schnapps)", "peach liqueur"),
    (r"apricot (brandy )?liqueur|apricot brandy", "apricot liqueur"),
    (r"pineapple.*liqueur", "pineapple liqueur"),
    (r"(sour )?(?<!pine)apple (schnapps|liqueur)|sour apple", "apple liqueur"),
    (r"cr[eè]me de banane|banana liqueur", "banana liqueur"),
    (r"melon liqueur|midori", "melon liqueur"),
    (r"limoncello", "limoncello"),
    (r"pimento dram|allspice dram", "allspice dram"),
    (r"sloe gin", "sloe gin"),
    (r"pear.*(liqueur|brandy|eau)|poire william", "pear liqueur"),
    (r"coconut (rum|liqueur)|malibu", "coconut rum"),
    (r"irish cream|baileys", "cream liqueur"),
    (r"advocaat", "advocaat"),
    (r"passion ?fruit liqueur|passoa", "passion fruit liqueur"),
    (r"ginger liqueur|domaine de canton", "ginger liqueur"),
    (r"pisco", "pisco"),
    # --- bottled brands that are just a base spirit, beer, wine or vermouth
    (r"appleton|havana club|bacardi|captain morgan|mount gay|plantation|diplomatico|el dorado|brugal|flor de ca[nñ]a|zacapa", "rum"),
    (r"novo fogo|leblon|ypioca|sagatiba", "cachaca"),
    (r"knob creek|old forester|woodford|maker'?s mark|buffalo trace|wild turkey|jim beam|red stag|four roses|bulleit|jack daniel|monkey shoulder|glenfiddich|glenmorangie|macallan|chivas", "whiskey"),
    (r"gordon'?s|tanqueray|beefeater|bombay|hendrick'?s|plymouth|sipsmith|monkey 47|roku", "gin"),
    (r"ketel one|grey goose|absolut|smirnoff|belvedere|stolichnaya|finlandia|ciroc", "vodka"),
    (r"remy martin|hennessy|courvoisier|martell|cardenal mendoza|torres 10|fundador", "brandy"),
    (r"arette|olmeca|patr[oó]n|jose cuervo|don julio|herradura|espol[oó]n|altos", "tequila"),
    (r"corona|erdinger|budvar|budweiser|heineken|weisbier|porter|pilsner|peroni|guinness|picon biere", "beer"),
    (r"mo[eë]t\b|\basti\b|spumante|veuve|bollinger", "sparkling wine"),
    (r"vermut|martini (rosato|rubino|ambrato|fiero)|^ambrato$|^rubino$|chamberyzette", "sweet vermouth"),
    (r"^thym$", "thyme"),
    # --- base spirits
    (r"genever|jenever", "genever"),
    (r"old tom", "old tom gin"),
    (r"\bgin\b", "gin"),
    (r"(vanilla|vanilia).*vodka", "vanilla vodka"),
    (r"(citrus|lemon|citron|citroen|orange|oranje|lime).*vodka", "citrus vodka"),
    (r"(raspberry|berry|currant|cherry|apple|pear|peach).*vodka", "fruit vodka"),
    (r"bison grass|zubr[oó]wka", "bison grass vodka"),
    (r"vodka", "vodka"),
    (r"mezcal", "mezcal"),
    (r"reposado", "reposado tequila"),
    (r"a[ñn]ejo.*tequila|tequila.*a[ñn]ejo", "anejo tequila"),
    (r"tequila", "blanco tequila"),
    (r"cacha[cç]a", "cachaca"),
    (r"agricole", "rhum agricole"),
    (r"spiced rum|rum.*spiced|bacardi spiced|kraken", "spiced rum"),
    (r"overproof|151|wray", "overproof rum"),
    (r"(dark|black|navy|demerara|jamaica|blackstrap|goslings|myers).*rum|rum.*(dark|navy|jamaica)", "dark rum"),
    (r"(light|white|blanco|silver|carta blanca|3 year|platino|plata).*rum|rum.*(light|white|blanco|3 year)", "white rum"),
    (r"(gold|aged|a[ñn]ejo|7 ?yo|7 year|8 year|12 year|15 year|reserva|v\.?s\.?o\.?p|xo).*rum|rum.*(aged|a[ñn]ejo|7|8|12)", "aged rum"),
    (r"\brh?um\b", "rum"),
    (r"bourbon", "bourbon"),
    (r"\brye\b", "rye whiskey"),
    (r"islay|peated|smoky|laphroaig|ardbeg|lagavulin|talisker", "peated scotch whisky"),
    (r"\bscotch\b|single malt|blended malt|dewar|johnnie walker|highland|speyside", "scotch whisky"),
    (r"irish whiske?y|jameson", "irish whiskey"),
    (r"japanese whisky|suntory|nikka|hibiki|toki", "japanese whisky"),
    (r"tennessee|jack daniel", "tennessee whiskey"),
    (r"whiske?y", "whiskey"),
    (r"calvados|apple brandy|applejack", "apple brandy"),
    (r"cognac", "cognac"),
    (r"armagnac", "armagnac"),
    (r"brandy|eau[- ]de[- ]vie", "brandy"),
    # --- dairy, egg, produce
    (r"egg white|aquafaba", "egg white"),
    (r"egg yolk", "egg yolk"),
    (r"\begg\b", "whole egg"),
    (r"ice[- ]cream", "ice cream"),
    (r"espresso|cold brew|\bcoffee\b", "coffee"),
    (r"cream|half-and-half", "cream"),
    (r"\bmilk\b", "milk"),
    (r"mint", "mint leaves"),
    (r"basil", "basil leaves"),
    (r"cucumber", "cucumber"),
    (r"ginger", "ginger"),
    (r"strawberr", "strawberries"),
    (r"raspberr", "raspberries"),
    (r"blackberr", "blackberries"),
    (r"blueberr", "blueberries"),
    (r"rosemary", "rosemary"),
    (r"thyme", "thyme"),
    (r"chil[il]|jalape|tabasco|hot sauce|sriracha", "chili"),
    (r"worcestershire", "worcestershire sauce"),
    (r"nutmeg|cinnamon|clove|cardamom|star anise|peppercorn", "spices"),
    (r"saline|salt solution", "saline solution"),
]
_COMPILED = [(re.compile(p), name) for p, name in RULES]

# Extra spellings people type that the rules above would not catch.
USER_ALIASES = {
    "simple syrup": "sugar syrup",
    "syrup": "sugar syrup",
    "sour mix": "lemon juice",
    "soda": "soda water",
    "sparkling": "sparkling wine",
    "bubbly": "sparkling wine",
    "triple": "orange liqueur",
    "bitters": "bitters",
    "rhum": "rum",
    "whisky": "whiskey",
    "scotch": "whiskey",
    "egg": "egg",
    "mint": "mint leaves",
    "lemon": "lemon juice",
    "lime": "lime juice",
    "orange": "orange juice",
    "coconut": "cream of coconut",
    "coffee": "coffee",
}

# Kinds people rarely tell apart at home share one name, so "rum" finds drinks
# made with aged, dark or white rum. Applied after the rules above.
SIMPLIFY = {
    "blanco tequila": "tequila", "reposado tequila": "tequila", "anejo tequila": "tequila",
    "white rum": "rum", "aged rum": "rum", "dark rum": "rum", "spiced rum": "rum",
    "overproof rum": "rum", "rhum agricole": "rum",
    "coconut rum": "coconut liqueur",
    "citrus vodka": "vodka", "vanilla vodka": "vodka", "fruit vodka": "vodka", "bison grass vodka": "vodka",
    "bourbon": "whiskey", "rye whiskey": "whiskey", "scotch whisky": "whiskey",
    "peated scotch whisky": "whiskey", "irish whiskey": "whiskey", "japanese whisky": "whiskey",
    "tennessee whiskey": "whiskey",
    "cognac": "brandy", "armagnac": "brandy",
    "old tom gin": "gin", "genever": "gin",
    "sloe gin": "sloe liqueur",
    "fino sherry": "sherry", "amontillado sherry": "sherry", "oloroso sherry": "sherry",
    "pedro ximenez sherry": "sherry",
    "aromatic bitters": "bitters", "orange bitters": "bitters", "peychaud's bitters": "bitters",
    "chocolate bitters": "bitters", "grapefruit bitters": "bitters", "celery bitters": "bitters",
    "peach bitters": "bitters",
    "green chartreuse": "chartreuse", "yellow chartreuse": "chartreuse",
    "white creme de cacao": "creme de cacao", "dark creme de cacao": "creme de cacao",
    "white creme de menthe": "creme de menthe", "green creme de menthe": "creme de menthe",
    "lillet blanc": "lillet", "lillet rouge": "lillet",
    "egg white": "egg", "egg yolk": "egg", "whole egg": "egg",
    "sugar": "sugar syrup", "demerara syrup": "sugar syrup",
    "blood orange juice": "orange juice",
}

# Generic words that cover several ingredients that stay separate.
FAMILIES = {
    "vermouth": {"sweet vermouth", "dry vermouth", "bianco vermouth"},
    "wine": {"red wine", "white wine", "sparkling wine"},
}


def expand(names):
    """Add family members for generic names and the generic name for specific ones."""
    out = set(names)
    for n in names:
        for family, members in FAMILIES.items():
            if n == family:
                out |= members
            elif n in members:
                out.add(family)
    return out


def _plain(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"\s*\([^)]*\)", "", text)  # drop "(freshly squeezed)" etc.
    text = BRAND_PREFIX.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,-'\"")


def canonical(name):
    """Return the standard ingredient name, or None if it should be dropped."""
    text = _plain(name)
    if not text or DROP.match(text):
        return None
    if text in USER_ALIASES:
        return SIMPLIFY.get(USER_ALIASES[text], USER_ALIASES[text])
    for pattern, standard in _COMPILED:
        if pattern.search(text):
            return SIMPLIFY.get(standard, standard)
    return SIMPLIFY.get(text, text)


def canonical_list(names):
    """Standardize a list, dropping removed items and duplicates, keeping order."""
    out = []
    for n in names:
        c = canonical(n)
        if c and c not in out:
            out.append(c)
    return out
