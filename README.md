# Drink Suggester

## Overview
The Drink Suggester (or BiritAI) is a web application that allows users to input a list of ingredients and receive possible drink combinations based on a comprehensive drinks database. This project utilizes a dataset of drinks to suggest creative and delicious drink options. (Tip: You can also check out the functioning website on render: https://drink-suggester.onrender.com/)

## Project Structure
```
drink-suggester
├── src
│   ├── app.py                    # Flask app and API routes
│   ├── models.py                 # SQLAlchemy Drink model (SQLite)
│   ├── database
│   │   ├── drinks_list.csv       # Drinks and ingredients loaded into the DB on first run
│   │   ├── drinks_list_full.csv  # Drinks with original measures, recipe, garnish and glass
│   │   └── flavor_map.json       # Ingredient keywords per flavor, used for flavor profiles
│   ├── templates
│   │   └── index.html            # Web UI
│   └── utils
│       ├── suggest.py            # Matching, autocorrect, exact match and "what to add next"
│       └── prepare_data.py       # Offline script that builds drinks_list_full.csv
├── Dockerfile
├── requirements.txt              # Runtime dependencies (pinned)
└── README.md
```

The SQLite database is created at `instance/drinks.db` and filled from `drinks_list.csv` the first time the app gets a request.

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

## Running with Docker

1. Build the Docker image:
   ```
   docker build -t drink-suggester .
   ```

2. Run the container:
   ```
   docker run -p 5000:5000 drink-suggester
   ```

3. Access the web application at [http://localhost:5000](http://localhost:5000).

### Rebuilding `drinks_list_full.csv` (optional)

`src/utils/prepare_data.py` merges `drinks_list.csv` with the [erwanlc/cocktails_recipe](https://huggingface.co/datasets/erwanlc/cocktails_recipe) dataset. It is not needed to run the app, so its extra dependency is not in `requirements.txt`:
```
pip install datasets
python src/utils/prepare_data.py
```

## Usage
To get drink suggestions:
1. Navigate to the application in your web browser.
2. Input your available ingredients in the provided field.
3. Submit the form to receive a list of possible drink combinations.

## API Usage

You can also use the `/suggest` API endpoint directly:

**Example cURL:**
```sh
curl -X POST http://localhost:5000/suggest \
  -H "Content-Type: application/json" \
  -d '{"ingredients": ["vodka", "lime juice", "triple sec"]}'
```

**Response:**
```json
{
  "probability": 0.87,
  "similar_drinks": [
    {
      "name": "cosmopolitan",
      "ingredients": ["vodka", "lime juice", "triple sec", "cranberry juice"],
      "similarity": 0.95
    }
    // ...
  ]
}
```
