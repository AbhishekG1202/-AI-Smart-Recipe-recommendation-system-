# 🥗 FitMunch — AI Smart Recipe Finder

**FitMunch** is an interactive, machine learning-powered recipe recommendation web application built with **Streamlit** and **Scikit-Learn**. It helps users discover tailored recipes based on the ingredients they already have in their kitchen, minimizing food waste and simplifying meal planning.

---

## ✨ Key Features

- **Smart Ingredient Matching:** Uses `MultiLabelBinarizer` and `NearestNeighbors` (with Cosine Similarity) to vectorize ingredients and retrieve the most relevant recipes.
- **Pantry Basics Integration:** Automatically accounts for common kitchen staples (e.g., salt, oil, garlic, ginger, turmeric, cumin) with a single toggle.
- **Ingredient Normalization & Aliasing:** Automatically cleans user input and maps common ingredient variations (e.g., *cilantro* $\rightarrow$ *coriander*, *curd/dahi* $\rightarrow$ *yogurt*, *olive oil* $\rightarrow$ *oil*).
- **Customizable Filtering:** Filter recommendations by dietary preference (**All**, **Vegetarian**, **Non-Vegetarian**), maximum cooking time, and desired result count.
- **Session-Aware Deduplication:** Tracks previously recommended dishes during a session and canonicalizes recipe names (stripping prefixes like *"homestyle"*, *"classic"*, or *"spicy"*) to ensure fresh, diverse suggestions.
- **Interactive Data Visualizations:** Displays dataset analytics (recipe category breakdown, cooking-time distributions) and real-time ingredient coverage charts using **Matplotlib**.
- **Built-in Recommender Evaluation:** Evaluates model retrieval performance on the fly using **Precision@K**, **Recall@K**, **Hit Rate@K**, and **Mean Reciprocal Rank (MRR)**.

---

## 🏗️ Project Structure

```text
FitMunch/
├── app.py                                      # Streamlit frontend & UI dashboard
├── fitmunch_model.py                           # Data preprocessing, ML model, & evaluation logic
├── recipe_dataset_1000.csv                     # Recipe dataset (1,000+ recipes)
├── FitMunch_ your body wrote the trolley.jpg   # Optional header banner image
└── README.md                                   # Project documentation
```

---

## 🛠️ Tech Stack

- **Frontend / UI:** [Streamlit](https://streamlit.io/)
- **Machine Learning:** [Scikit-Learn](https://scikit-learn.org/) (`NearestNeighbors`, `MultiLabelBinarizer`)
- **Data Manipulation:** [Pandas](https://pandas.pydata.org/)
- **Data Visualization:** [Matplotlib](https://matplotlib.org/)

---

## 🚀 Getting Started

### Prerequisites

Ensure you have **Python 3.8+** installed on your system.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/fitmunch.git
   cd fitmunch
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install streamlit pandas scikit-learn matplotlib
   ```

### Running the Application

Launch the Streamlit server from the root directory:
```bash
streamlit run app.py
```
The application will open automatically in your default browser at `http://localhost:8501`.

---

## 📊 Dataset Requirements

The application expects `recipe_dataset_1000.csv` in the root directory with the following required columns:

| Column | Description |
| :--- | :--- |
| `Recipe_Name` | Name of the dish |
| `Ingredients` | Comma/semicolon-separated list of raw ingredients |
| `Category` | Dietary classification (`Vegetarian`, `Non-Vegetarian`, `Veg`, `Non-Veg`) |
| `Cuisine_Type` | Regional or culinary style |
| `Cooking_Time_Min` | Active cooking time in minutes |
| `Instructions` | Step-by-step preparation guide |

*Optional columns (`Prep_Time_Min`, `Servings`, `Ingredient_Quantities`, `Recipe_ID`) are automatically handled with sensible defaults if omitted.*

---

## 🧠 How It Works

1. **Vectorization (`fitmunch_model.py`):** All recipe ingredient lists are cleaned, standardized via an alias dictionary, and encoded into a binary presence/absence matrix using `MultiLabelBinarizer`.
2. **Nearest Neighbor Retrieval:** User-provided ingredients are transformed into the same vector space, and a brute-force `NearestNeighbors` model computes cosine distances across all recipes.
3. **Multi-Factor Ranking:** Candidate recipes are scored and sorted by:
   - **Unseen Status:** Prioritizes dishes not yet shown in the current session.
   - **User Ingredient Coverage (`Match %`):** Percentage of your available ingredients utilized by the recipe.
   - **Jaccard Similarity:** Overall overlap between your ingredients and the recipe's full ingredient list.
   - **Recipe Coverage:** Percentage of the recipe's required ingredients you already own.

---

## 📈 Model Evaluation

FitMunch includes an automated offline evaluation pipeline (`evaluate_recommender`) that simulates partial ingredient queries by hiding $20\%$ of a recipe's ingredients and measuring how accurately the model retrieves similar dishes (Jaccard similarity $\ge 50\%$):

- **Precision@5:** Proportion of top-5 recommended recipes that are relevant.
- **Recall@5:** Proportion of all relevant recipes captured in the top 5.
- **Hit Rate@5:** Percentage of test queries with at least one relevant match in the top 5.
- **MRR (Mean Reciprocal Rank):** Evaluates how high the first relevant recipe appears in the ranked list.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to fork the repository and submit a pull request.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
