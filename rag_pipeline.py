
from __future__ import annotations
import os, time, json, yaml
import pandas as pd
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from sklearn.metrics.pairwise import cosine_similarity
from utils.nutrition import NutritionDB, goal_distance, check_constraints

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_embedding_model(cfg):
    model_name = cfg["embedding_model"]
    return SentenceTransformer(model_name)

def start_chroma(cfg):
    client = chromadb.PersistentClient(path=cfg["chroma_path"])
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=cfg["embedding_model"])
    coll = client.get_or_create_collection(name=cfg["collection_name"], embedding_function=ef)
    return coll

def retrieve(coll, query: str, top_k: int):
    res = coll.query(
    query_texts=[query],
    n_results=top_k,
    include=["metadatas", "documents", "distances", "embeddings"]
)

    items = []
    for i in range(len(res["ids"][0])):
        items.append({
            "id": res["ids"][0][i],
            "doc": res["documents"][0][i],
            "meta": res["metadatas"][0][i],
            "distance": res["distances"][0][i],
        })
    # Convert distance to similarity (Chroma returns cosine distance in some configs)
    for it in items:
        it["similarity"] = 1 - it["distance"]
    return items

def score_items(items, nutr_db: NutritionDB, cfg, user_filters):
    # user_filters: dict with diets, allergies, conditions, goals
    w_sim = cfg["rerank_weight_similarity"]
    w_con = cfg["rerank_weight_constraints"]
    w_goal = cfg["rerank_weight_goals"]
    cond_cfg = cfg["conditions"]
    goals = user_filters["goals"]

    scored = []
    for it in items:
        meta = it["meta"]
        # compute nutrition
        ingredients = [s.strip() for s in meta["ingredients"].split(";")]
        nutr, _dbg = nutr_db.compute_recipe_nutrition(ingredients)

        # constraints
        recipe_tags = (meta.get("tags","") or "").lower()
        ok, violations = check_constraints(
            nutr,
            recipe_tags=",".join([t.strip() for t in recipe_tags.split(",")]),
            diets=user_filters["diets"],
            allergies=user_filters["allergies"],
            conditions_cfg=cond_cfg,
            conditions_selected=user_filters["conditions"],
        )

        # goal closeness
        gdist = goal_distance(nutr, goals)
        goal_score = 1.0 - min(1.0, gdist)  # higher is better

        final = (w_sim * it["similarity"]) + (w_con * (1.0 if ok else 0.3)) + (w_goal * goal_score)

        scored.append({
            **it,
            "nutrition": nutr,
            "ok": ok,
            "violations": violations,
            "goal_score": goal_score,
            "final_score": final
        })
    scored.sort(key=lambda x: x["final_score"], reverse=True)
    return scored

def template_generate(query: str, top_items: List[Dict[str, Any]], subs_df: pd.DataFrame) -> str:
    lines = [f"Personalized suggestions for: **{query}**", ""]
    for i, it in enumerate(top_items, 1):
        m = it["meta"]
        nutr = it["nutrition"]
        vtxt = ("✅ Meets constraints" if it["ok"] else "⚠️ " + "; ".join(it["violations"][:2]))
        lines.append(f"**{i}. {m['title']}** ({m.get('cuisine','')} • tags: {m.get('tags','')})")
        lines.append(f"   Calories ~ {nutr['calories']:.0f}, Protein {nutr['protein_g']:.0f}g, Fat {nutr['fat_g']:.0f}g, Carbs {nutr['carbs_g']:.0f}g, Sodium {nutr['sodium_mg']:.0f}mg — {vtxt}")
        # Substitution hints (simple heuristic: if any ingredient has a known substitution)
        ingrs = [s.split(":")[0].strip().lower() for s in m["ingredients"].split(";")]
        suggs = []
        for src in subs_df["from"].str.lower().unique():
            if src in ingrs:
                reps = subs_df[subs_df["from"].str.lower()==src]
                for _, row in reps.iterrows():
                    suggs.append(f"Swap **{row['from']}** → **{row['to']}** ({row['reason']})")
        if suggs:
            lines.append("   Substitutions: " + "; ".join(suggs[:3]))
        lines.append("")
    return "\n".join(lines)

def run_rag(query: str, user_filters: Dict[str, Any], cfg_path="config.yaml") -> Dict[str, Any]:
    cfg = load_config(cfg_path)
    coll = start_chroma(cfg)
    nutr_db = NutritionDB.from_csv("data/ingredient_nutrition.csv")
    subs_df = pd.read_csv("data/substitutions.csv")

    t0 = time.time()
    items = retrieve(coll, query, cfg["top_k"])
    scored = score_items(items, nutr_db, cfg, user_filters)
    latency_ms = int((time.time() - t0) * 1000)

    # Generation (template by default)
    text = template_generate(query, scored[:3], subs_df)

    return {
        "latency_ms": latency_ms,
        "results": scored,
        "text": text
    }
