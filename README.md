# Drink Suggester

## Overview
The Drink Suggester (or BiritAI) is a web application that allows users to input a list of ingredients and receive possible drink combinations based on a comprehensive drinks database. This project utilizes a dataset of drinks to suggest creative and delicious drink options. (Tip: You can also check out the functioning website on render: https://drink-suggester.onrender.com/)

What it does:
- **Your bar:** list what you have and see what you can make now, what you're one ingredient away from, and how to make each drink (recipe, glass, garnish).
- **Suggest next:** the ingredients that would unlock the most new drinks.
- **Describe it:** search in plain words, e.g. "something fruity and light with gin, no egg" or "like a negroni but lighter".

## Project Structure
```
drink-suggester
├── src
│   ├── app.py                    # Flask app and API routes
│   ├── models.py                 # SQLAlchemy Drink model (SQLite)
│   ├── database
│   │   ├── drinks_clean.csv      # Dataset the app loads (built by build_clean_data.py)
│   │   ├── ingredient_aliases.json  # Brand/original names -> standard ingredient names
│   │   ├── flavor_map.json       # Standard ingredients per flavor, for flavor profiles
│   │   ├── drinks_list.csv       # Simplified source list (input to the build)
│   │   └── drinks_list_full.csv  # Original recipes with measures, method, garnish and glass
│   ├── templates
│   │   └── index.html            # Web UI
│   └── utils
│       ├── canonical.py          # Maps brands, variants and typing to standard ingredient names
│       ├── suggest.py            # Matching, exact match and "what to add next"
│       ├── nl_search.py          # Free-text search (Claude if configured, keywords otherwise)
│       ├── build_clean_data.py   # Rebuilds drinks_clean.csv and ingredient_aliases.json
│       └── prepare_data.py       # Offline script that builds drinks_list_full.csv
├── Dockerfile
├── requirements.txt              # Runtime dependencies (pinned)
└── README.md
```

The SQLite database is created at `instance/drinks_v2.db` and filled from `drinks_clean.csv` the first time the app gets a request.

## How matching works
- **Standard ingredient names.** Every ingredient, in the data and in what you type, goes through `canonical.py`: "Cointreau", "triple sec" and "orange curaçao" all become *orange liqueur*, "simple syrup" becomes *sugar syrup*, "lemon" becomes *lemon juice*. Brand names from the original recipes are in `ingredient_aliases.json`, so "tanqueray" or "kahlua" work too. Typos are fixed with fuzzy matching.
- **Families.** "rum" in your bar matches drinks that call for white, dark or aged rum, and "white rum" matches a recipe that just says "rum". The same goes for whiskey, tequila, gin, vodka, brandy and sherry.
- **Rare ingredients count more.** Each ingredient is weighted by how rare it is (IDF), so sharing green Chartreuse with a drink matters more than sharing lime juice. The match score combines how much of the drink you have with how much of your bar it uses.
- **What to add next** ranks ingredients by how many drinks they would let you make right away, with near misses as a tie-breaker.

## Setup Instructions
1. Clone the repository:
   ```
   git clone https://github.com/xavier-joao/drink-suggester.git
   cd drink-suggester
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Run the application from the repository root:
   ```
   python -m src.app
   ```

4. Access the web application in your browser at `http://localhost:5000`.

### Optional: smarter free-text search with Claude
Set an Anthropic API key and "Describe it" will use Claude to read the request, which copes with loose phrasing ("a summery tiki thing", "margarita-ish, not too sweet"). Claude only turns the text into filters; the drinks always come from the app's own data.
```
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-haiku-5-5   # optional, this is the default
```
Without a key (or if the call fails) a built-in keyword parser is used, so the feature works either way. On Render, add the key under the service's Environment settings.

## Running with Docker

1. Build the Docker image:
   ```
   docker build -t drink-suggester .
   ```

2. Run the container (add `-e ANTHROPIC_API_KEY=...` to enable Claude):
   ```
   docker run -p 5000:5000 drink-suggester
   ```

3. Access the web application at [http://localhost:5000](http://localhost:5000).

## Rebuilding the data (optional)

`drinks_clean.csv` is rebuilt from the original recipes in `drinks_list_full.csv`, using the rules in `canonical.py`. Run this after changing those rules:
```
python -m src.utils.build_clean_data
```
Then delete `instance/drinks_v2.db` so the app reloads the data.

`src/utils/prepare_data.py` merges `drinks_list.csv` with the [erwanlc/cocktails_recipe](https://huggingface.co/datasets/erwanlc/cocktails_recipe) dataset to produce `drinks_list_full.csv`. It needs an extra package:
```
pip install datasets
python src/utils/prepare_data.py
```

## Usage
1. Navigate to the application in your web browser.
2. Add the ingredients you have, or describe what you're in the mood for.
3. Open "How to make it" on any drink for the recipe.

## API Usage

### `POST /suggest`
```sh
curl -X POST http://localhost:5000/suggest \
  -H "Content-Type: application/json" \
  -d '{"ingredients": ["vodka", "lime", "cointreau", "cranberry"], "exact_match": false}'
```
With `"exact_match": true`, only drinks made entirely from your ingredients are returned.

**Response (shortened):**
```json
{
  "similar_drinks": [
    {
      "name": "white cosmo",
      "ingredients": ["citrus vodka", "orange liqueur", "cranberry juice", "lime juice"],
      "similarity": 1.0,
      "missing_ingredients": [],
      "missing_count": 0,
      "ingredient_matches": [
        {"user_ingredient": "cointreau", "matched_ingredient": "orange liqueur", "score": 95, "original_user_ingredient": null}
      ],
      "recipe": "SHAKE all ingredients with ice and fine strain into chilled glass.",
      "glass": "Martini glass",
      "garnish": "Orange zest twist",
      "flavors": {"fruity": 0.75, "sour": 0.25}
    }
  ],
  "summary": {"can_make": 7, "missing_one": 21},
  "best_guess": ["vodka", "lime juice", "orange liqueur", "cranberry juice"],
  "corrections": []
}
```

### `POST /suggest_next`
```sh
curl -X POST http://localhost:5000/suggest_next \
  -H "Content-Type: application/json" \
  -d '{"ingredients": ["gin"], "top_n": 5}'
```
Returns `suggestions`, each with `ingredient`, `unlocks` (drinks it makes possible right away), a 0–1 `score` and example `matching_drinks`.

### `POST /search`
```sh
curl -X POST http://localhost:5000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "like a negroni but lighter"}'
```
Returns the `filters` it understood (`include`, `exclude`, `flavors`, `strength`, `like`, `source`: `llm` or `keywords`) and the matching `similar_drinks`.

### `GET /ingredients`
The list of standard ingredient names, used for autocomplete.
