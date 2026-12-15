# Restaurant Menu Recommender — AI-08
#**App Url:**

https://app-template-kit-44111142-unwkkzysfrckhbff2i2ajc.streamlit.app/

A Streamlit application that recommends up to three dishes and a main + side combo based on a customer's taste, diet and budget. Recommendations are restricted to the uploaded CSV menu.

## Problem statement
Customers describe what they want in natural language. The application extracts preferences and recommends suitable dishes **only from the supplied restaurant menu**.

## Dataset
- File: `data/restaurant_menu.csv`
- 60 synthetic sample rows (the assignment requires at least 50).
- Columns: `item_id`, `dish_name`, `cuisine`, `veg`, `spice_level`, `price`, `allergens`.
- Replace the sample with a licensed/public dataset if required. Allergen values are illustrative sample data, not verified product declarations.

## Technology
Python, Streamlit, Pandas and Groq API.

## AI workflow and prompt design
1. Customer enters a natural-language request.
2. `structured_prompt.txt` extracts diet, budget, spice level, cuisine and excluded allergens as JSON.
3. The user can review/override preferences in the UI.
4. `recommender.py` applies vegetarian, budget, spice, cuisine and allergen filters using Pandas **before** calling the recommendation model.
5. Only filtered rows and the required columns are sent to Groq.
6. `rule_based_prompt.txt` establishes hard constraints; `contextual_prompt.txt` explains the customer context and JSON output.
7. `validate_recommendations()` checks every returned item ID against the filtered CSV rows. Unknown IDs are rejected. Combo IDs and total are also checked locally.
8. Streamlit displays the verified dishes and combo.

### Three prompt types
- **Rule-based prompt:** fixed constraints; no invented dishes, no out-of-menu IDs, no combo above budget.
- **Structured prompt:** asks the model to extract preferences into a predictable JSON schema.
- **Contextual prompt:** supplies the customer's request and eligible menu context to select relevant dishes.

Prompt files are stored in `prompts/`.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Create `.env` from `.env.example`, then add your Groq key:
```env
GROQ_API_KEY=your_actual_key
```
Never commit `.env` or place a key in source code.

## Run
```bash
streamlit run app.py
```
Upload a CSV using the sidebar, or use the bundled sample. The application checks required columns and invalid data.

## Tests
Run:
```bash
python -m unittest discover -s tests -v
```
See `test-log.md` for the 10 deterministic test cases and their recorded results. Live Groq integration requires a valid API key and should be tested separately.

## Deployment
1. Push the repository to GitHub.
2. Create a Streamlit Community Cloud app pointing to `app.py`.
3. Add `GROQ_API_KEY` in **App settings → Secrets** (TOML format: `GROQ_API_KEY = "your_key"`).
4. Deploy and test with the sample CSV.
5. Replace the placeholder below with the actual deployment URL.

Live app link: _Add your Streamlit Community Cloud URL after deployment._

## Responsible AI
- Allergen filtering is based only on the uploaded menu file. The application cannot verify kitchen practices, cross-contact, or incomplete source data. Customers must confirm allergen safety with the restaurant.
- Do not upload personal, confidential, or sensitive data.
- The application rejects recommendations whose IDs are not present in the eligible menu.
- The sample menu is synthetic and allergen labels are illustrative.
