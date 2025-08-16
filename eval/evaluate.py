
import time, json, yaml, pandas as pd, numpy as np
from rag_pipeline import run_rag

QUERIES = [
    ("high protein salad", {"diets": [], "allergies": [], "conditions": [], "goals": {"calories":550, "protein_g":30, "fat_g":20, "carbs_g":60, "sodium_mg":800}}, {"expected_any_of": ["r1"]}),
    ("vegan high fiber bowl", {"diets": ["vegan"], "allergies": [], "conditions": [], "goals": {"calories":600, "protein_g":20, "fat_g":25, "carbs_g":70, "sodium_mg":700}}, {"expected_any_of": ["r2","r7"]}),
    ("low sodium vegetarian", {"diets": ["vegetarian"], "allergies": [], "conditions": ["hypertension"], "goals": {"calories":500, "protein_g":25, "fat_g":18, "carbs_g":55, "sodium_mg":600}}, {"expected_any_of": ["r4","r7","r8","r6"]}),
]

def main():
    latencies = []
    hits1, hits3 = 0, 0
    relevances = []
    for q, filters, truth in QUERIES:
        t0 = time.time()
        out = run_rag(q, filters)
        lat = (time.time() - t0)*1000
        latencies.append(lat)
        ids = [r["id"] for r in out["results"]]
        exp = set(truth["expected_any_of"])
        if ids and ids[0] in exp:
            hits1 += 1
        if any(i in exp for i in ids[:3]):
            hits3 += 1
        # crude relevance: inverse rank of first expected
        rel = 0.0
        for rank, rid in enumerate(ids[:10], start=1):
            if rid in exp:
                rel = 1.0/rank
                break
        relevances.append(rel)

    print(f"Mean latency: {np.mean(latencies):.1f} ms")
    print(f"Top-1 hit rate: {hits1}/{len(QUERIES)} = {hits1/len(QUERIES):.2f}")
    print(f"Top-3 hit rate: {hits3}/{len(QUERIES)} = {hits3/len(QUERIES):.2f}")
    print(f"Avg relevance (1/rank of first hit): {np.mean(relevances):.2f}")

if __name__ == "__main__":
    main()
