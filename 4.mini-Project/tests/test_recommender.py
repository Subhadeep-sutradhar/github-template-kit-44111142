import sys
from pathlib import Path
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recommender import load_and_validate_menu, filter_menu, validate_recommendations

ROOT = Path(__file__).resolve().parents[1]

class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.menu = load_and_validate_menu(ROOT / "data" / "restaurant_menu.csv")

    def test_valid_sample(self):
        self.assertGreaterEqual(len(self.menu), 50)

    def test_missing_column(self):
        from io import StringIO
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            load_and_validate_menu(StringIO("item_id,dish_name\n1,A\n"))

    def test_empty_csv(self):
        from io import StringIO
        with self.assertRaises(ValueError):
            load_and_validate_menu(StringIO(""))

    def test_vegetarian_filter(self):
        result = filter_menu(self.menu, diet="Vegetarian")
        self.assertTrue((result.veg == "Yes").all())

    def test_budget_filter(self):
        result = filter_menu(self.menu, budget=100)
        self.assertTrue((result.price <= 100).all())

    def test_nut_allergen_exclusion(self):
        menu = pd.concat([self.menu, pd.DataFrame([{
            "item_id":"NUT1","dish_name":"Nut Special","cuisine":"Test","veg":"Yes",
            "spice_level":1,"price":50,"allergens":"nuts;dairy"}])], ignore_index=True)
        result = filter_menu(menu, excluded_allergens=["nuts"])
        self.assertNotIn("NUT1", result.item_id.tolist())

    def test_no_matching_allergen_is_safe(self):
        result = filter_menu(self.menu, excluded_allergens=["nuts"])
        self.assertFalse(result.allergens.fillna("").str.lower().str.contains(r"(^|;)nuts(;|$)", regex=True).any())

    def test_impossible_budget(self):
        result = filter_menu(self.menu, budget=1)
        self.assertTrue(result.empty)

    def test_unknown_ai_id_rejected(self):
        eligible = filter_menu(self.menu, budget=500)
        result = validate_recommendations({"recommendations":[
            {"item_id":"NOT_IN_MENU","reason":"made up"}],"combo":None}, eligible, 500)
        self.assertEqual(result["recommendations"], [])

    def test_over_budget_combo_rejected(self):
        eligible = filter_menu(self.menu, budget=500)
        ids = eligible.item_id.tolist()
        payload = {"recommendations":[], "combo":{
            "main_item_id":ids[0], "side_item_id":ids[1], "reason":"test"}}
        # Deliberately set budget below the pair's actual total.
        total = float(eligible.iloc[0].price + eligible.iloc[1].price)
        result = validate_recommendations(payload, eligible, total - 1)
        self.assertIsNone(result["combo"])

if __name__ == "__main__":
    unittest.main()
