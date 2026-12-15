"""Data validation, deterministic filtering and strict AI-output verification."""
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["item_id", "dish_name", "cuisine", "veg", "spice_level", "price", "allergens"]
PROMPT_COLUMNS = ["item_id", "dish_name", "cuisine", "veg", "spice_level", "price", "allergens"]


def load_and_validate_menu(source: Any) -> pd.DataFrame:
    """Read and validate a menu CSV. Raises ValueError with a user-friendly message."""
    try:
        frame = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV file is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("The CSV file has headers but no menu rows.")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    frame = frame[REQUIRED_COLUMNS].copy()
    for column in ["item_id", "dish_name", "cuisine", "veg", "allergens"]:
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame["veg"] = frame["veg"].str.title()
    if not frame["veg"].isin(["Yes", "No"]).all():
        raise ValueError("Column 'veg' must contain only Yes or No.")
    frame["spice_level"] = pd.to_numeric(frame["spice_level"], errors="coerce")
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    if frame[["spice_level", "price"]].isna().any().any():
        raise ValueError("spice_level and price must contain valid numbers.")
    if not frame["spice_level"].between(1, 5).all():
        raise ValueError("spice_level must be between 1 and 5.")
    if (frame["price"] < 0).any():
        raise ValueError("price cannot be negative.")
    if (frame["item_id"] == "").any() or frame["item_id"].duplicated().any():
        raise ValueError("item_id values must be non-empty and unique.")
    if (frame["dish_name"] == "").any():
        raise ValueError("dish_name cannot be empty.")
    frame["spice_level"] = frame["spice_level"].astype(int)
    return frame


def _allergen_set(value: Any) -> set[str]:
    if pd.isna(value):
        return set()
    return {part.strip().lower() for part in str(value).split(";")
            if part.strip() and part.strip().lower() not in {"none", "nan"}}


def filter_menu(menu: pd.DataFrame, diet="Any", budget=None, spice_level=None,
                cuisine="Any", excluded_allergens=None) -> pd.DataFrame:
    """Apply all hard filters with Pandas before rows are passed to the LLM."""
    result = menu.copy()
    if diet == "Vegetarian":
        result = result[result["veg"].str.lower() == "yes"]
    elif diet == "Non-vegetarian":
        result = result[result["veg"].str.lower() == "no"]
    if budget is not None:
        result = result[result["price"] <= float(budget)]
    if spice_level is not None:
        result = result[result["spice_level"] <= int(spice_level)]
    if cuisine and cuisine != "Any":
        result = result[result["cuisine"].str.casefold() == str(cuisine).casefold()]
    excluded = {str(x).strip().lower() for x in (excluded_allergens or [])}
    if excluded:
        result = result[~result["allergens"].apply(lambda x: bool(_allergen_set(x) & excluded))]
    return result.reset_index(drop=True)


def extract_json_object(content: str) -> dict:
    """Parse JSON, tolerating a surrounding Markdown code fence but not malformed output."""
    text = (content or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("AI response must be a JSON object.")
    return value


def format_menu_for_prompt(menu: pd.DataFrame) -> str:
    """Send only required menu columns and only rows that passed local filters."""
    return menu[PROMPT_COLUMNS].to_json(orient="records", force_ascii=False)


def validate_recommendations(payload: dict, eligible: pd.DataFrame, budget: float) -> dict:
    """Reject unknown IDs, duplicate dishes, and combos that exceed budget."""
    allowed = eligible.set_index("item_id", drop=False)
    recommendations = []
    seen = set()
    raw_recommendations = payload.get("recommendations", [])
    if not isinstance(raw_recommendations, list):
        raise ValueError("recommendations must be a JSON array.")
    for item in raw_recommendations[:3]:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("item_id", "")).strip()
        if item_id not in allowed.index or item_id in seen:
            continue
        row = allowed.loc[item_id]
        seen.add(item_id)
        reason = str(item.get("reason", "Matches the selected preferences.")).strip()
        recommendations.append({
            "item_id": item_id, "dish_name": row["dish_name"], "price": float(row["price"]),
            "cuisine": row["cuisine"], "spice_level": int(row["spice_level"]),
            "reason": reason[:300] or "Matches the selected preferences."
        })

    combo_result = None
    combo = payload.get("combo")
    if isinstance(combo, dict):
        main_id = str(combo.get("main_item_id", "")).strip()
        side_id = str(combo.get("side_item_id", "")).strip()
        if main_id in allowed.index and side_id in allowed.index and main_id != side_id:
            main = allowed.loc[main_id]
            side = allowed.loc[side_id]
            total = float(main["price"]) + float(side["price"])
            if total <= float(budget):
                combo_result = {
                    "main": {"item_id": main_id, "dish_name": main["dish_name"], "price": float(main["price"])},
                    "side": {"item_id": side_id, "dish_name": side["dish_name"], "price": float(side["price"])},
                    "total": total,
                    "reason": str(combo.get("reason", "A combination within your budget."))[:300]
                }
    return {"recommendations": recommendations, "combo": combo_result}
