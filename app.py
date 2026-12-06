
import re
from pathlib import Path
from urllib.parse import quote_plus

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from fitmunch_model import (
    BASIC_PANTRY, clean_ingredients, load_system,
    get_recommendations, evaluate_recommender
)

st.set_page_config(
    page_title="FitMunch | AI Smart Recipe",
    page_icon="🥗",
    layout="wide"
)

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "recipe_dataset_1000.csv"
IMAGE_FILE = ROOT / "FitMunch_ your body wrote the trolley.jpg"


@st.cache_resource
def get_model(path):
    return load_system(path)


if not DATA_FILE.exists():
    st.error("Recipe dataset not found.")
    st.stop()

try:
    data, model, encoder = get_model(str(DATA_FILE))
except Exception as exc:
    st.error(f"Model loading error: {exc}")
    st.stop()


def show_charts(data, recommendations=None):
    left, right = st.columns(2)

    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        data["Category"].value_counts().plot(kind="bar", ax=ax)
        ax.set_title("Recipes by category")
        ax.set_xlabel("Category")
        ax.set_ylabel("Recipes")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        fig, ax = plt.subplots(figsize=(7, 4))
        data["Cooking_Time_Min"].plot(
            kind="hist", bins=12, ax=ax, edgecolor="black"
        )
        ax.set_title("Cooking-time distribution")
        ax.set_xlabel("Cooking time (minutes)")
        ax.set_ylabel("Recipes")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if recommendations is not None and not recommendations.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        plot_data = recommendations.head(10).sort_values("Match")
        ax.barh(plot_data["Recipe_Name"], plot_data["Match"])
        ax.set_title("Ingredient coverage")
        ax.set_xlabel("Ingredient coverage (%)")
        ax.set_xlim(0, 100)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


if IMAGE_FILE.exists():
    st.image(str(IMAGE_FILE), use_container_width=True)

st.title("🥗 FitMunch — AI Smart Recipe Finder")
st.caption("Find recipes using your ingredients.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Recipes", f"{len(data):,}")
m2.metric("Unique recipes", f"{data['Recipe_Name'].nunique():,}")
m3.metric("Known ingredients", f"{len(encoder.classes_):,}")
m4.metric("Cuisines", f"{data['Cuisine_Type'].nunique():,}")

with st.sidebar:
    st.header("Find your next meal")
    ingredients_text = st.text_area(
        "Ingredients you have",
        placeholder="potato, tomato, onion, rice"
    )
    pantry = st.checkbox("Include pantry basics", value=True)
    category = st.selectbox(
        "Food preference", ["All", "Vegetarian", "Non-Vegetarian"]
    )
    max_time = st.slider("Maximum cooking time", 10, 120, 60)
    recipe_count = st.slider("Number of recipes", 1, 20, 8)
    find_clicked = st.button(
        "🍽 Find recipes", type="primary", use_container_width=True
    )
    with st.expander("Pantry ingredients"):
        st.write(", ".join(BASIC_PANTRY))


if "seen_recipes" not in st.session_state:
    st.session_state.seen_recipes = set()
if "recommendations" not in st.session_state:
    st.session_state.recommendations = pd.DataFrame()

if find_clicked:
    ingredients = set(clean_ingredients(ingredients_text))
    if pantry:
        ingredients.update(BASIC_PANTRY)

    if not ingredients:
        st.warning("Enter ingredients to search.")
    else:
        known = ingredients.intersection(set(encoder.classes_))
        unknown = ingredients - set(encoder.classes_)

        if unknown:
            st.warning("Unknown ingredients: " + ", ".join(sorted(unknown)))

        if not known:
            st.error("No ingredients found in the dataset.")
        else:
            result = get_recommendations(
                data, model, encoder, ingredients, category,
                max_time, recipe_count, st.session_state.seen_recipes
            )
            st.session_state.recommendations = result

            if result.empty:
                st.warning("No recipes match these filters.")
            else:
                st.session_state.seen_recipes.update(
                    result["Recipe_Name"].tolist()
                )

recommendations = st.session_state.recommendations

if not recommendations.empty:
    st.subheader("Recommended recipes")
    st.success(f"{len(recommendations)} recipes found")

    for position, (_, recipe) in enumerate(
        recommendations.iterrows(), start=1
    ):
        title = (
            f"{position}. {recipe['Recipe_Name']} | "
            f"{recipe['Match_Level']} match ({recipe['Match']}%)"
        )

        with st.expander(title, expanded=(position == 1)):
            left, right = st.columns([1, 2])

            with left:
                image_query = quote_plus(
                    str(recipe["Recipe_Name"]) + " Indian food recipe"
                )
                st.markdown(
                    f"[View food images](https://www.google.com/search?"
                    f"tbm=isch&q={image_query})"
                )
                status = (
                    "Previously recommended"
                    if recipe["Previously_Seen"] else "New recommendation"
                )
                st.caption(status)
                st.caption(
                    f"Category: {recipe['Category']} · "
                    f"Cuisine: {recipe['Cuisine_Type']}"
                )

            with right:
                a, b, c, d = st.columns(4)
                a.metric("Prep", f"{int(recipe['Prep_Time_Min'])} min")
                b.metric("Cooking", f"{int(recipe['Cooking_Time_Min'])} min")
                c.metric("Total", f"{int(recipe['Total_Time_Min'])} min")
                d.metric("Servings", f"{int(recipe['Servings'])}")

                st.markdown(f"**Ingredient match: {recipe['Match_Level']}**")
                st.progress(min(max(float(recipe["Match"]) / 100, 0), 1))
                st.write(f"**You have:** {recipe['Matched']}")
                st.write(f"**Still needed:** {recipe['Additional_Ingredients']}")

            st.markdown("#### Ingredients")
            quantities = str(recipe["Ingredient_Quantities"]).strip()

            if quantities:
                for item in quantities.split(";"):
                    if item.strip():
                        st.write(f"- {item.strip()}")
            else:
                st.write(str(recipe["Ingredients"]))

            st.markdown("#### Cooking process")
            steps = str(recipe["Instructions"]).strip()

            if re.search(r"(^|\n)\s*\d+\.", steps):
                for line in steps.splitlines():
                    if line.strip():
                        st.write(line.strip())
            else:
                st.write(steps)

            if "Recipe_ID" in recipe.index:
                st.caption(f"Recipe ID: {recipe['Recipe_ID']}")
else:
    st.info("Enter ingredients and select **Find recipes**.")

st.divider()
st.subheader("Dataset insights")
show_charts(data, recommendations)

st.subheader("Model evaluation")


@st.cache_data
def run_evaluation():
    return evaluate_recommender(data, model, encoder)


try:
    evaluation = run_evaluation()

    if evaluation is None:
        st.warning("Not enough similar recipes to evaluate.")
    else:
        k = evaluation["k"]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric(f"Precision@{k}", f"{evaluation['precision_at_k']:.1f}%")
        e2.metric(f"Recall@{k}", f"{evaluation['recall_at_k']:.1f}%")
        e3.metric(f"Hit Rate@{k}", f"{evaluation['hit_rate_at_k']:.1f}%")
        e4.metric("MRR", f"{evaluation['mrr']:.1f}%")
        st.caption(
            f"Test queries: {evaluation['queries']} | "
            f"Similarity threshold: {evaluation['threshold']:.0%}"
        )
except Exception as exc:
    st.warning(f"Evaluation error: {exc}")

st.caption("Evaluation uses ingredient similarity, not actual user ratings.")

if not recommendations.empty:
    e1, e2, e3 = st.columns(3)
    e1.metric(
        "Average ingredient coverage",
        f"{recommendations['Match'].mean():.1f}%"
    )
    e2.metric(
        "Average recipe coverage",
        f"{recommendations['Recipe_Coverage'].mean():.1f}%"
    )
    unseen = (~recommendations["Previously_Seen"]).mean() * 100
    e3.metric("New recipes", f"{unseen:.1f}%")

st.caption("FitMunch • AI Recipe Finder")
