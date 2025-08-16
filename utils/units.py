
from __future__ import annotations
import re

GRAM_ALIASES = {"g", "gram", "grams", "gm"}
ML_ALIASES = {"ml", "milliliter", "milliliters"}

# For simplicity, treat ml≈g for water-like items. This is good enough for a demo.
def parse_ingredient_amount(raw: str) -> tuple[str, float]:
    """
    Parse strings like 'chicken breast:200g' -> ('chicken breast', 200.0)
    Accepts variants like 'olive oil: 1 tbsp' (where 1 tbsp = 13.6g approx) via a small mapping.
    """
    s = raw.strip()
    if ":" in s:
        name, amount = s.split(":", 1)
    else:
        # if there's no ":" assume it's just a name; default 100g
        return s.strip().lower(), 100.0

    name = name.strip().lower()
    amount = amount.strip().lower()

    # Simple tablespoon/teaspoon conversions (approx, per water-like density or standard)
    tbsp_g = 13.6
    tsp_g = 4.5

    m = re.match(r"([\d\.]+)\s*(\w+)?", amount)
    if not m:
        return name, 100.0

    qty = float(m.group(1))
    unit = (m.group(2) or "g").lower()

    if unit in GRAM_ALIASES:
        grams = qty
    elif unit in ML_ALIASES:
        grams = qty
    elif unit in {"tbsp", "tablespoon", "tablespoons"}:
        grams = qty * tbsp_g
    elif unit in {"tsp", "teaspoon", "teaspoons"}:
        grams = qty * tsp_g
    else:
        # Default to grams
        grams = qty

    return name, grams
