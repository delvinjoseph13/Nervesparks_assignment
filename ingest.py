
from __future__ import annotations
import os, yaml, pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

def load_config(path="config.yaml"):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)

def build_docs(recipes_df: pd.DataFrame):
    docs = []
    for _, r in recipes_df.iterrows():
        text = f"{r['title']} | cuisine: {r['cuisine']} | tags: {r['tags']} | ingredients: {r['ingredients']} | instructions: {r['instructions']}"
        meta = {
            "id": r["id"],
            "title": r["title"],
            "cuisine": r["cuisine"],
            "tags": r["tags"],
            "ingredients": r["ingredients"],
        }
        docs.append((r["id"], text, meta))
    return docs

def main():
    cfg = load_config("config.yaml")
    os.makedirs(cfg["chroma_path"], exist_ok=True)

    recipes = pd.read_csv("data/recipes.csv")
    docs = build_docs(recipes)

    client = chromadb.PersistentClient(path=cfg["chroma_path"])
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=cfg["embedding_model"])

    # Drop existing collection if present for a clean re-ingest
    try:
        client.delete_collection(cfg["collection_name"])
    except Exception:
        pass

    coll = client.get_or_create_collection(name=cfg["collection_name"], embedding_function=ef)

    ids = [d[0] for d in docs]
    texts = [d[1] for d in docs]
    metas = [d[2] for d in docs]

    coll.add(ids=ids, documents=texts, metadatas=metas)

    print(f"Ingested {len(ids)} recipes into Chroma collection '{cfg['collection_name']}'.")

if __name__ == "__main__":
    main()
