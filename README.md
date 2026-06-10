# Food Assistant — Orderly Chat

A food recommendation chatbot that suggests menu items based on natural language queries. Uses semantic search (embeddings via Ollama) over a Burger King menu dataset with a keyword fallback.

## How it works

1. User sends a query (e.g. "healthy lunch ideas")
2. The query is embedded using Ollama's `nomic-embed-text` model
3. Cosine similarity finds the closest matching menu item
4. If similarity is too low, a keyword-based fallback kicks in
5. The response includes a natural-language reply with optional nutritional details

## Project structure

```
├── api.py              # Flask API with /recommend endpoint
├── recommender.py      # Embedding & similarity logic
├── engineer_data.py    # Preprocesses raw CSV with health columns
├── frontend.html       # Chat UI (open directly in browser)
├── data/               # CSV dataset (gitignored)
└── .gitignore
```

## Setup

1. Install [Ollama](https://ollama.com) and pull the embedding model:
   ```
   ollama pull nomic-embed-text
   ```

2. Install Python dependencies:
   ```
   pip install flask flask-cors pandas numpy requests
   ```

3. (Optional) Run data engineering:
   ```
   python engineer_data.py
   ```

4. Start the API:
   ```
   python api.py
   ```

5. Open `frontend.html` in your browser and start chatting.

## API

`POST /recommend` — accepts `{"query": "..."}` and returns `{recommendation, details, response}`.
