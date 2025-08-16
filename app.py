
import os
import yaml
import streamlit as st
import pandas as pd
from rag_pipeline import run_rag

st.set_page_config(page_title="Recipe & Nutrition RAG", page_icon="🥗", layout="wide")

@st.cache_data
def load_cfg():
    with open("config.yaml","r") as f:
        return yaml.safe_load(f)

cfg = load_cfg()

st.title("🥗 Recipe & Nutrition RAG")
st.caption("Personalized meal suggestions with dietary restrictions, health conditions, and nutrition goals.")

with st.sidebar:
    st.header("Filters")
    diets = st.multiselect("Dietary patterns", options=cfg["diets"], default=[])
    allergies = st.multiselect("Allergies to avoid", options=cfg["allergies"], default=[])
    conditions = st.multiselect("Health conditions", options=["diabetes","hypertension","ckd"], default=[])

    st.header("Nutrition Goals (per meal)")
    g = cfg["default_goals"]
    calories = st.number_input("Calories", min_value=200, max_value=1200, value=int(g["calories"]), step=50)
    protein = st.number_input("Protein (g)", min_value=5, max_value=100, value=int(g["protein_g"]), step=5)
    fat = st.number_input("Fat (g)", min_value=5, max_value=80, value=int(g["fat_g"]), step=5)
    carbs = st.number_input("Carbs (g)", min_value=5, max_value=150, value=int(g["carbs_g"]), step=5)
    sodium = st.number_input("Sodium (mg)", min_value=50, max_value=2500, value=int(g["sodium_mg"]), step=50)

query = st.text_input("What are you in the mood for? (e.g., 'high-protein vegetarian dinner under 600 calories')", "high-protein dinner with low sodium")
if st.button("Find Meals", type="primary"):
    user_filters = {
        "diets": [d.lower() for d in diets],
        "allergies": [a.lower() for a in allergies],
        "conditions": [c.lower() for c in conditions],
        "goals": {
            "calories": float(calories),
            "protein_g": float(protein),
            "fat_g": float(fat),
            "carbs_g": float(carbs),
            "sodium_mg": float(sodium)
        }
    }
    with st.spinner("Retrieving and scoring recipes..."):
        result = run_rag(query, user_filters)

    st.success(f"Done in {result['latency_ms']} ms")
    st.markdown(result["text"])

    # Show scored table
    rows = []
    for it in result["results"][:8]:
        m = it["meta"]; n = it["nutrition"]
        rows.append({
            "id": it["id"], "title": m["title"], "cuisine": m.get("cuisine",""), "tags": m.get("tags",""),
            "similarity": round(it["similarity"],3),
            "goal_score": round(it["goal_score"],3),
            "ok": it["ok"],
            "final_score": round(it["final_score"],3),
            "cal": int(n["calories"]), "P(g)": int(n["protein_g"]), "F(g)": int(n["fat_g"]), "C(g)": int(n["carbs_g"]),
            "Fiber(g)": int(n["fiber_g"]), "Sugar(g)": int(n["sugar_g"]), "Na(mg)": int(n["sodium_mg"])
        })
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No results matched your constraints. Try relaxing filters or adjusting goals.")

st.markdown("---")
st.caption("Tip: Update `data/recipes.csv` with your own recipes and run `python ingest.py`.")
