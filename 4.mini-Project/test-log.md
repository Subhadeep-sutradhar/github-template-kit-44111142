# Test log — AI-08

Local deterministic tests are implemented in `tests/test_recommender.py`. Results below are for the rule/data layer, not a live Groq service call.

| # | Test input / condition | Expected result | Result |
|---|---|---|---|
| 1 | Valid sample CSV with 60 rows | Load and validate | PASS |
| 2 | CSV missing `price` column | Clear validation error | PASS |
| 3 | Empty CSV | Clear empty-file error | PASS |
| 4 | Vegetarian filter | Only `veg=Yes` rows | PASS |
| 5 | Budget ₹100 | No price above ₹100 | PASS |
| 6 | Exclude nuts | No row tagged nuts | PASS |
| 7 | Exclude nuts where no dish has nuts | All otherwise eligible rows remain | PASS |
| 8 | Impossible budget ₹1 | Empty result | PASS |
| 9 | AI returns unknown item ID | Unknown dish rejected | PASS |
| 10 | Combo exceeds budget | Combo rejected | PASS |

## Prompt improvement and re-test
One improvement made: the recommendation prompt was strengthened to explicitly prohibit inventing menu IDs and to require `combo: null` when no eligible pair fits the budget. The deterministic post-response validation remains the final safeguard. The local tests confirm ID and combo checks; a live before/after Groq quality comparison has **not** been run because it requires an API key. Do not report an unrun live comparison as a pass.

## Allergen edge case
The local test verifies that excluded allergen tags are removed before prompt formatting. The app also displays a responsible-AI note: allergen information comes only from the menu file and does not verify cross-contact.
