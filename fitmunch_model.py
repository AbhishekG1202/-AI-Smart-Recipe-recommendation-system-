
import re
import random
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.neighbors import NearestNeighbors

BASIC_PANTRY = [
    "salt", "oil", "garlic", "ginger", "chilli powder",
    "turmeric", "cumin", "coriander powder", "black pepper",
    "mustard seeds", "green chilli", "ghee"
]

ALIASES = {
    "chili powder": "chilli powder", "chili": "chilli",
    "cilantro": "coriander", "olive oil": "oil",
    "vegetable oil": "oil", "pepper powder": "black pepper",
    "curd": "yogurt", "dahi": "yogurt"
}


def clean_ingredients(value):
    parts = re.split(r",|;|\n", str(value))
    result = []
    for part in parts:
        item = re.sub(r"\s+", " ", part.strip().lower())
        item = ALIASES.get(item, item)
        if item and item not in result:
            result.append(item)
    return result


def load_data(csv_path):
    data = pd.read_csv(csv_path)
    required = [
        "Recipe_Name", "Ingredients", "Category",
        "Cuisine_Type", "Cooking_Time_Min", "Instructions"
    ]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    data = data.dropna(subset=required).copy()
    data["Cooking_Time_Min"] = pd.to_numeric(
        data["Cooking_Time_Min"], errors="coerce"
    )
    data = data.dropna(subset=["Cooking_Time_Min"])
    data["Ingredient_List"] = data["Ingredients"].apply(clean_ingredients)

    defaults = {
        "Prep_Time_Min": 10,
        "Servings": 2,
        "Ingredient_Quantities": ""
    }
    for column, default in defaults.items():
        if column not in data:
            data[column] = default

    data["Prep_Time_Min"] = pd.to_numeric(
        data["Prep_Time_Min"], errors="coerce"
    ).fillna(10)
    data["Servings"] = pd.to_numeric(
        data["Servings"], errors="coerce"
    ).fillna(2)
    data["Total_Time_Min"] = (
        data["Prep_Time_Min"] + data["Cooking_Time_Min"]
    )
    return data.reset_index(drop=True)


def train_model(data):
    encoder = MultiLabelBinarizer()
    matrix = encoder.fit_transform(data["Ingredient_List"])
    model = NearestNeighbors(metric="cosine", algorithm="brute")
    model.fit(matrix)
    return model, encoder, matrix


def load_system(csv_path):
    data = load_data(csv_path)
    model, encoder, _ = train_model(data)
    return data, model, encoder


def canonical_dish_name(name):
    prefixes = [
        "classic ", "homestyle ", "spicy ", "quick ", "healthy ",
        "gujarati style ", "punjabi style ", "south indian style ",
        "one-pot ", "restaurant style ", "garlic ", "lemon ",
        "herb ", "mild ", "masala ", "family ", "weeknight ",
        "coconut ", "tawa ", "chef's special ", "fresh "
    ]
    value = re.sub(r"\s+", " ", str(name).strip().lower())
    while True:
        for prefix in prefixes:
            if value.startswith(prefix):
                value = value[len(prefix):].strip()
                break
        else:
            return value


def get_recommendations(
    data, model, encoder, user_ingredients,
    category="All", max_time=60, count=8, previously_seen=None
):
    previously_seen = previously_seen or set()
    known = set(user_ingredients)
    query_items = [x for x in known if x in encoder.classes_]

    if not query_items:
        return pd.DataFrame()

    query = encoder.transform([query_items])
    distances, indices = model.kneighbors(query, n_neighbors=len(data))
    ordered = data.iloc[indices[0]].copy()
    ordered["Model_Distance"] = distances[0]
    scored = []

    for _, recipe in ordered.iterrows():
        recipe_set = set(recipe["Ingredient_List"])
        matched = known & recipe_set
        additional = recipe_set - known
        union = known | recipe_set

        coverage = len(matched) / len(known) * 100 if known else 0
        recipe_coverage = (
            len(matched) / len(recipe_set) * 100 if recipe_set else 0
        )
        similarity = len(matched) / len(union) * 100 if union else 0

        row = recipe.copy()
        row["Match"] = round(coverage, 1)
        row["Recipe_Coverage"] = round(recipe_coverage, 1)
        row["Similarity"] = round(similarity, 1)
        row["Matched"] = ", ".join(sorted(matched)) if matched else "None"
        row["Additional_Ingredients"] = (
            ", ".join(sorted(additional)) if additional else "None"
        )
        row["Previously_Seen"] = str(recipe["Recipe_Name"]) in previously_seen
        row["Dish_Key"] = canonical_dish_name(recipe["Recipe_Name"])
        row["Match_Level"] = (
            "High" if coverage >= 70 else
            "Medium" if coverage >= 40 else "Low"
        )
        scored.append(row)

    if not scored:
        return pd.DataFrame()

    result = pd.DataFrame(scored)

    if category == "Vegetarian":
        result = result[
            result["Category"].str.lower().isin(["veg", "vegetarian"])
        ]
    elif category == "Non-Vegetarian":
        result = result[
            result["Category"].str.lower().isin(
                ["non-veg", "non-vegetarian"]
            )
        ]

    result = result[result["Cooking_Time_Min"] <= max_time]
    result = result.sort_values(
        ["Previously_Seen", "Match", "Similarity",
         "Recipe_Coverage", "Model_Distance"],
        ascending=[True, False, False, False, True]
    )
    result = result.drop_duplicates(subset=["Dish_Key"], keep="first")
    return result.head(count).reset_index(drop=True)


def evaluate_recommender(
    data, model, encoder, top_k=5, relevance_threshold=0.5
):
    rng = random.Random(42)
    precisions, recalls, hits, reciprocal_ranks = [], [], [], []

    for row_index, recipe in data.iterrows():
        target = set(recipe["Ingredient_List"])
        if len(target) < 2:
            continue

        items = sorted(target)
        hide_count = min(max(1, round(len(items) * 0.2)), len(items) - 1)
        hidden = set(rng.sample(items, hide_count))
        query_items = [x for x in target - hidden if x in encoder.classes_]

        if not query_items:
            continue

        query = encoder.transform([query_items])
        _, indices = model.kneighbors(query, n_neighbors=len(data))
        target_key = canonical_dish_name(recipe["Recipe_Name"])
        relevant = set()

        for idx, candidate in data.iterrows():
            if idx == row_index:
                continue
            if canonical_dish_name(candidate["Recipe_Name"]) == target_key:
                continue

            other = set(candidate["Ingredient_List"])
            union = target | other
            similarity = len(target & other) / len(union) if union else 0

            if similarity >= relevance_threshold:
                relevant.add(idx)

        if not relevant:
            continue

        ranked = []
        for idx in indices[0]:
            candidate = data.iloc[idx]
            if idx == row_index:
                continue
            if canonical_dish_name(candidate["Recipe_Name"]) == target_key:
                continue
            ranked.append(idx)
            if len(ranked) >= top_k:
                break

        if not ranked:
            continue

        found = [idx for idx in ranked if idx in relevant]
        precisions.append(len(found) / top_k)
        recalls.append(len(found) / len(relevant))
        hits.append(float(bool(found)))

        first = next(
            (rank for rank, idx in enumerate(ranked, 1) if idx in relevant),
            None
        )
        reciprocal_ranks.append(1 / first if first else 0)

    total = len(precisions)
    if not total:
        return None

    return {
        "queries": total,
        "precision_at_k": sum(precisions) / total * 100,
        "recall_at_k": sum(recalls) / total * 100,
        "hit_rate_at_k": sum(hits) / total * 100,
        "mrr": sum(reciprocal_ranks) / total * 100,
        "k": top_k,
        "threshold": relevance_threshold
    }
