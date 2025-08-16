# Recipe & Nutrition RAG with Dietary Restrictions

A Retrieval-Augmented Generation (RAG) demo that suggests meals based on your dietary restrictions, allergies, health conditions, and nutrition goals. Built with **Streamlit**, **ChromaDB**, and **Sentence Transformers**.

> Works offline for retrieval and scoring. If you provide an LLM key (OpenAI etc.), it will optionally generate richer, natural-language responses. Without a key, it still returns structured, helpful suggestions using a templated generator.

---

## ✨ Features

- **RAG retrieval** over a recipe database using `sentence-transformers` (`all-MiniLM-L6-v2`) and **Chroma**.
- **Dietary filters & allergies** (e.g., vegan, gluten-free, nut-free, dairy-free, egg-free).
- **Health-condition aware** constraints (e.g., diabetes → lower net carbs; hypertension → lower sodium).
- **Nutrition goal optimization** (calories, protein, fat, carbs) with a transparent scoring breakdown.
- **Ingredient substitutions** with simple interaction rules (e.g., swap butter → olive oil).
- **Explainability**: shows why a recipe was selected and which constraints it meets/violates.
- **Evaluation**: simple retrieval accuracy & latency script (`eval/evaluate.py`).

---

## 🧱 Tech Stack & RAG Design

- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2` by default, configurable in `config.yaml`).
- **Vector DB**: **ChromaDB** (local, in `./chroma/` by default).
- **Chunking**: recipe-level documents (title + ingredients + instructions + derived tags).
- **Retrieval**: top-k by cosine similarity, re-ranked by **constraint satisfaction** and **nutrition-goal distance**.
- **Generation**: 
  - Default: a safe **template-based** generator to keep the demo runnable without API keys.
  - Optional: set `OPENAI_API_KEY` to enable LLM summarization of retrieved context.

---

## 🚀 Quickstart

```bash
# 1) Create environment
pip install -r requirements.txt


# 2) Build the vector index
python ingest.py

# 3) Run the app
streamlit run app.py

if the above command not work go with

#4) Run the App (using this if the above command not working)
python -m streamlit run app.py
```

Streamlit will print a local URL; open it in your browser.

---

## ⚙️ Configuration

All knobs live in **`config.yaml`**:
- Embedding model, Chroma path, top_k, re-rank weights.
- Thresholds for diabetes/CKD/hypertension, e.g., max sodium or target net carbs.
- Default nutrition goals used when the user doesn’t provide exact numbers.

---

## 📂 Repository Layout

```
.
├── app.py                      # Streamlit UI
├── ingest.py                   # Build the vector store from data/
├── rag_pipeline.py             # Retrieval, scoring, generation
├── utils/
│   ├── nutrition.py            # Nutrition calculator & goal scoring
│   └── units.py                # Lightweight unit parsing
├── data/
│   ├── recipes.csv             # Example recipes
│   ├── ingredient_nutrition.csv# Macro & sodium DB (per 100g unless noted)
│   └── substitutions.csv       # Simple substitution rules
├── eval/
│   └── evaluate.py             # Basic retrieval accuracy + latency
├── config.yaml                 # All config in one place
├── requirements.txt
└── README.md
```

---

## 🔎 Evaluation

```
python eval/evaluate.py
```

This prints:
- Mean retrieval latency (ms)
- Top-1/Top-3 hit rate for a tiny QA set (toy ground truth IDs)
- Average relevance score

For deeper evaluation, you can plug in **RAGAS** later.

---

## 📄 License

MIT
