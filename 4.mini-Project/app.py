
"""Streamlit UI for the Restaurant Menu Recommender (AI-08)."""
from pathlib import Path
import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from recommender import (
    REQUIRED_COLUMNS, load_and_validate_menu, filter_menu,
    extract_json_object, validate_recommendations, format_menu_for_prompt,
)

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Restaurant Menu Recommender", page_icon="🍽️", layout="wide")
st.title("🍽️ Restaurant Menu Recommender")
st.caption("Find dishes that match your taste, diet and budget — only from the uploaded menu.")

with st.sidebar:
    st.header("Menu data")
    uploaded = st.file_uploader("Upload restaurant_menu.csv", type=["csv"])
    st.caption("The sample menu contains 60 synthetic dishes and is used when no file is uploaded.")
    st.divider()
    st.subheader("API configuration")
    st.caption("Add GROQ_API_KEY to .env locally or Streamlit Community Cloud → App settings → Secrets.")
    model_name = st.text_input("Groq model", value="openai/gpt-oss-120b")

try:
    if uploaded is not None:
        menu = load_and_validate_menu(uploaded)
        st.success("Uploaded menu loaded successfully.")
    else:
        menu = load_and_validate_menu(ROOT / "data" / "restaurant_menu.csv")
except (ValueError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
    st.error(f"Menu file error: {exc}")
    st.stop()

st.subheader("Menu preview")
st.dataframe(menu, use_container_width=True, hide_index=True)
st.caption(f"{len(menu)} menu items available.")

st.subheader("Tell us what you feel like eating")
request_text = st.text_area(
    "Describe your preferences in one sentence",
    placeholder="Example: I want vegetarian South Indian food, mildly spicy, under ₹200 and no nuts.",
    height=90,
)
col_a, col_b = st.columns(2)
with col_a:
    manual_veg = st.selectbox("Diet preference", ["Any", "Vegetarian", "Non-vegetarian"])
    manual_budget = st.number_input("Maximum budget (₹)", min_value=0, value=250, step=10)
with col_b:
    manual_spice = st.select_slider("Maximum spice level", options=[1, 2, 3, 4, 5], value=3)
    cuisine_options = ["Any"] + sorted(menu["cuisine"].dropna().astype(str).unique().tolist())
    manual_cuisine = st.selectbox("Preferred cuisine", cuisine_options)

st.caption("Allergen exclusions are applied locally with Pandas before any menu rows are sent to Groq.")
allergen_values = sorted({
    token.strip().lower()
    for cell in menu["allergens"].fillna("none").astype(str)
    for token in cell.split(";")
    if token.strip().lower() not in {"", "none", "nan"}
})
excluded_allergens = st.multiselect("Exclude allergens", allergen_values)

api_key = st.secrets.get("GROQ_API_KEY", None) if hasattr(st, "secrets") else None
api_key = api_key or os.getenv("GROQ_API_KEY")

if st.button("Find my dishes", type="primary", use_container_width=True):
    if not request_text.strip():
        st.warning("Please describe what you would like to eat.")
        st.stop()
    if not api_key:
        st.error("Groq API key not found. Add GROQ_API_KEY to your .env file or Streamlit Secrets.")
        st.stop()

    client = Groq(api_key=api_key)
    extract_prompt = (ROOT / "prompts" / "structured_prompt.txt").read_text(encoding="utf-8")
    rule_prompt = (ROOT / "prompts" / "rule_based_prompt.txt").read_text(encoding="utf-8")
    context_prompt = (ROOT / "prompts" / "contextual_prompt.txt").read_text(encoding="utf-8")

    with st.spinner("Understanding your preferences..."):
        try:
            extraction = client.chat.completions.create(
                model=model_name,
                temperature=0,
                messages=[
                    {"role": "system", "content": extract_prompt},
                    {"role": "user", "content": request_text},
                ],
                response_format={"type": "json_object"},
            )
            preferences = extract_json_object(extraction.choices[0].message.content)
        except Exception as exc:
            st.error(f"Preference extraction failed: {exc}")
            st.stop()

    # User-visible controls override extracted values; these filters run before recommendation.
    diet = manual_veg if manual_veg != "Any" else preferences.get("diet", "Any")
    budget = min(float(manual_budget), float(preferences.get("budget", manual_budget))) if preferences.get("budget") is not None else float(manual_budget)
    spice = min(int(manual_spice), int(preferences.get("spice_level", manual_spice) or manual_spice))
    cuisine = manual_cuisine if manual_cuisine != "Any" else preferences.get("cuisine", "Any")
    preferences.update({
        "diet": diet,
        "budget": budget,
        "spice_level": spice,
        "cuisine": cuisine,
        "excluded_allergens": excluded_allergens
    })

    eligible = filter_menu(
        menu,
        diet=diet,
        budget=budget,
        spice_level=spice,
        cuisine=cuisine,
        excluded_allergens=excluded_allergens
    )
    st.session_state["preferences"] = preferences
    st.session_state["eligible"] = eligible

    st.subheader("Extracted preferences — review")
    st.json(preferences)
    st.metric("Dishes remaining after Pandas filters", len(eligible))
    if eligible.empty:
        st.warning("No menu items match these constraints. Increase the budget or relax a filter.")
        st.stop()

    # Only the filtered, minimal columns are sent to the recommendation prompt.
    menu_context = format_menu_for_prompt(eligible)
    system_prompt = rule_prompt + "\n\n" + context_prompt
    with st.spinner("Selecting dishes from the filtered menu..."):
        try:
            result = client.chat.completions.create(
                model=model_name,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": (
                        "Customer request: " + request_text +
                        "\nPreferences JSON: " + json.dumps(preferences) +
                        "\nEligible menu rows (the only allowed source):\n" + menu_context +
                        "\nReturn JSON with keys recommendations (exactly up to 3 objects containing "
                        "item_id and reason) and combo (main_item_id, side_item_id, reason). "
                        "Use null for combo if no valid pair fits the budget."
                    )},
                ],
                response_format={"type": "json_object"},
            )
            payload = extract_json_object(result.choices[0].message.content)
            safe = validate_recommendations(payload, eligible, budget)
        except Exception as exc:
            st.error(f"Recommendation failed or returned invalid data: {exc}")
            st.info("No unverified AI recommendations have been displayed.")
            st.stop()

    st.subheader("Your recommendations")
    if not safe["recommendations"]:
        st.info("The model did not return any verifiable recommendations. Try changing your preferences.")
    else:
        cards = st.columns(min(3, len(safe["recommendations"])))
        for idx, dish in enumerate(safe["recommendations"]):
            with cards[idx]:
                st.markdown("### " + dish["dish_name"])
                st.markdown(f"**₹{dish['price']:.0f}** · {dish['cuisine']}")
                st.write(dish["reason"])
                st.caption(f"Menu ID: {dish['item_id']} · Spice: {dish['spice_level']}/5")

    st.subheader("Suggested combo")
    combo = safe["combo"]
    if combo:
        left, right = st.columns(2)
        for col, key, label in [(left, "main", "Main"), (right, "side", "Side")]:
            dish = combo[key]
            with col:
                st.markdown(f"**{label}: {dish['dish_name']}**")
                st.write(f"₹{dish['price']:.0f}")
        st.success(f"Combo total: ₹{combo['total']:.0f} — {combo['reason']}")
    else:
        st.info("No verified main + side combination fits within the selected budget.")

    st.caption(
        "Responsible AI: allergen information is taken only from the uploaded menu file. "
        "Please confirm ingredients and cross-contact risks directly with the restaurant."
    )
