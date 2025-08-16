
from __future__ import annotations
import pandas as pd
import numpy as np
from .units import parse_ingredient_amount

class NutritionDB:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df["ingredient"] = self.df["ingredient"].str.lower().str.strip()
        self.df.set_index("ingredient", inplace=True)

    @classmethod
    def from_csv(cls, path: str):
        df = pd.read_csv(path)
        return cls(df)

    def lookup(self, ingredient: str):
        key = ingredient.lower().strip()
        return self.df.loc[key] if key in self.df.index else None

    def compute_recipe_nutrition(self, ingredients_list):
        """
        ingredients_list: iterable of strings like 'chicken breast:200g'
        Returns dict of totals.
        """
        totals = {
            "calories": 0.0, "protein_g": 0.0, "fat_g": 0.0, "carbs_g": 0.0,
            "fiber_g": 0.0, "sugar_g": 0.0, "sodium_mg": 0.0, "potassium_mg": 0.0
        }
        debug_rows = []
        for raw in ingredients_list:
            name, grams = parse_ingredient_amount(raw)
            row = self.lookup(name)
            if row is None:
                continue
            factor = grams / float(row["per"])
            for k in totals.keys():
                totals[k] += float(row[k]) * factor
            debug_rows.append((name, grams, factor))

        return totals, debug_rows

def goal_distance(nutr, goals):
    keys = ["calories","protein_g","fat_g","carbs_g","sodium_mg"]
    dist = 0.0
    for k in keys:
        if k in nutr and k in goals and goals[k] > 0:
            dist += abs(nutr[k] - goals[k]) / goals[k]
    return dist / len(keys)

def check_constraints(nutr, recipe_tags, diets, allergies, conditions_cfg, conditions_selected):
    """
    Returns (ok: bool, violations: list[str])
    """
    violations = []

    # Diet tags
    for d in diets:
        if d not in recipe_tags:
            violations.append(f"Requires '{d}' but recipe is not tagged {d}.")

    # Allergies (simple string contains check on tags & ingredient names could be added during ingest)
    for a in allergies:
        if a in recipe_tags or a in recipe_tags.replace("-", " "):
            violations.append(f"Contains {a}.")

    # Health conditions
    if "diabetes" in conditions_selected:
        net_carbs = nutr.get("carbs_g",0) - nutr.get("fiber_g",0)
        max_nc = conditions_cfg["diabetes"]["max_net_carbs_g"]
        if net_carbs > max_nc:
            violations.append(f"Net carbs {net_carbs:.0f}g > {max_nc}g (diabetes).")
        if nutr.get("fiber_g",0) < conditions_cfg["diabetes"]["prefer_fiber_g"]:
            violations.append(f"Fiber {nutr.get('fiber_g',0):.0f}g < preferred fiber (diabetes).")

    if "hypertension" in conditions_selected:
        max_na = conditions_cfg["hypertension"]["max_sodium_mg"]
        if nutr.get("sodium_mg",0) > max_na:
            violations.append(f"Sodium {nutr.get('sodium_mg',0):.0f}mg > {max_na}mg (hypertension).")

    if "ckd" in conditions_selected:
        if nutr.get("protein_g",0) > conditions_cfg["ckd"]["max_protein_g"]:
            violations.append(f"Protein {nutr.get('protein_g',0):.0f}g > CKD target.")
        if nutr.get("potassium_mg",0) > conditions_cfg["ckd"]["max_potassium_mg"]:
            violations.append(f"Potassium {nutr.get('potassium_mg',0):.0f}mg > CKD target.")

    return len(violations) == 0, violations
