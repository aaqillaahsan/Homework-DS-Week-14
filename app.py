"""Titanic Survival Explorer: EDA and a saved-model prediction app.

Run from the project folder:
    streamlit run app.py

Train the model first:
    python train_model.py
"""
from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Explorer",
    page_icon="🚢",
    layout="wide",
)

st.title("Titanic Survival Explorer 🚢")
st.write(
    "Explore the Titanic passenger data, then use a trained machine-learning "
    "model to estimate whether a passenger would have survived."
)
st.markdown(
    "Dataset: *Titanic - Machine Learning from Disaster* "
    "(Kaggle training set, 891 passengers)."
)

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "train.csv"
MODELS_DIR = HERE / "models"
MODEL_PATH = MODELS_DIR / "titanic.joblib"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"

@st.cache_data
def load_data():
    """Read the Kaggle training CSV once and cache the result."""
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


df = load_data()

if df is None:
    st.error(
        "The dataset was not found. Download Kaggle's train.csv and place it "
        "inside the project's data/ folder. See README.md for instructions."
    )
    st.stop()

required_columns = {
    "PassengerId", "Survived", "Pclass", "Sex", "Age",
    "SibSp", "Parch", "Fare", "Embarked",
}
missing_columns = sorted(required_columns - set(df.columns))
if missing_columns:
    st.error(f"train.csv is missing required columns: {', '.join(missing_columns)}")
    st.stop()

class_options = sorted(df["Pclass"].dropna().astype(int).unique().tolist())
sex_options = sorted(df["Sex"].dropna().astype(str).unique().tolist())

with st.sidebar:
    st.header("Data filters")
    st.caption("Choose which passengers appear in the table, metrics, and charts.")

    selected_classes = st.multiselect(
        "Passenger class",
        options=class_options,
        default=class_options,
        format_func=lambda value: {
            1: "1st class",
            2: "2nd class",
            3: "3rd class",
        }.get(value, str(value)),
    )

    selected_sexes = st.multiselect(
        "Sex",
        options=sex_options,
        default=sex_options,
    )

    histogram_column = st.selectbox(
        "Histogram variable",
        options=["Age", "Fare"],
        index=0,
        help="Choose which passenger measurement to compare by survival outcome.",
    )

    st.divider()
    st.caption("Download the currently filtered passenger data.")

view = df[
    df["Pclass"].isin(selected_classes)
    & df["Sex"].isin(selected_sexes)
].copy()

if view.empty:
    st.warning("No passengers match the selected filters. Choose at least one class and sex in the sidebar.")
    st.stop()

with st.sidebar:
    st.download_button(
        "Download filtered CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="titanic_filtered.csv",
        mime="text/csv",
        use_container_width=True,
    )

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", f"{len(view):,}")
col2.metric("Survival rate", f"{view['Survived'].mean():.1%}")
col3.metric("Missing values", f"{int(view.isna().sum().sum()):,}")

st.subheader("Passenger data")
st.dataframe(view, hide_index=True, height=280, use_container_width=True)

# Two EDA chart tabs and one prediction tab, following the class example.
tab_survival, tab_distribution, tab_predict = st.tabs(
    ["Survival by class", "Age / fare distribution", "Predict survival"]
)

def explain(why: str, what: str, so_what: str) -> None:
    """Show the WHY / WHAT / SO WHAT explanation used in the lecture."""
    st.info(
        f"**WHY this chart?** {why}\n\n"
        f"**WHAT it shows:** {what}\n\n"
        f"**SO WHAT?** {so_what}"
    )


with tab_survival:
    class_summary = (
        view.groupby("Pclass", as_index=False)
        .agg(passengers=("Survived", "size"), survival_rate=("Survived", "mean"))
    )
    class_summary["Class"] = class_summary["Pclass"].map(
        {1: "1st class", 2: "2nd class", 3: "3rd class"}
    )
    class_summary["Rate label"] = class_summary["survival_rate"].map(
        lambda value: f"{value:.1%}"
    )

    fig = px.bar(
        class_summary,
        x="Class",
        y="survival_rate",
        text="Rate label",
        hover_data={"passengers": True, "survival_rate": ":.1%", "Rate label": False},
        title="Survival rate by passenger class",
        labels={"survival_rate": "Survival rate", "Class": "Passenger class"},
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

    highest = class_summary.loc[class_summary["survival_rate"].idxmax()]
    lowest = class_summary.loc[class_summary["survival_rate"].idxmin()]
    explain(
        why="Passenger class is one of the required model features. Comparing class-level survival rates helps us inspect its relationship with the target.",
        what=(
            f"In the filtered data, {highest['Class']} has the highest survival rate "
            f"({highest['survival_rate']:.1%}) and {lowest['Class']} has the lowest "
            f"({lowest['survival_rate']:.1%})."
        ),
        so_what="Passenger class may provide useful information to the classifier, but a group rate does not determine an individual passenger's outcome.",
    )

with tab_distribution:
    chart_data = view[[histogram_column, "Survived"]].dropna().copy()
    chart_data["Survival outcome"] = chart_data["Survived"].map(
        {0: "Did not survive", 1: "Survived"}
    )

    fig = px.histogram(
        chart_data,
        x=histogram_column,
        color="Survival outcome",
        nbins=30,
        barmode="overlay",
        opacity=0.65,
        title=f"{histogram_column} distribution by survival outcome",
        labels={histogram_column: histogram_column, "count": "Passengers"},
    )
    st.plotly_chart(fig, use_container_width=True)

    survivor_data = chart_data.loc[chart_data["Survived"] == 1, histogram_column]
    non_survivor_data = chart_data.loc[chart_data["Survived"] == 0, histogram_column]
    median_parts = []
    if not survivor_data.empty:
        median_parts.append(f"survivors: {survivor_data.median():.1f}")
    if not non_survivor_data.empty:
        median_parts.append(f"non-survivors: {non_survivor_data.median():.1f}")
    median_text = "; ".join(median_parts) if median_parts else "no values available"

    explain(
        why=f"A histogram shows the centre, spread, and overlap of {histogram_column.lower()} values for the two survival outcomes.",
        what=(
            f"The chart contains {len(chart_data):,} passengers with a recorded "
            f"{histogram_column.lower()} value. Median {histogram_column.lower()}: {median_text}."
        ),
        so_what="Compare the distributions to see whether this feature may help distinguish the two outcomes. Missing values for the selected variable are excluded from this chart.",
    )

@st.cache_resource
def load_model():
    """Load the model once; training is kept outside the Streamlit app."""
    return joblib.load(MODEL_PATH)


def prepare_input(values: dict, model) -> pd.DataFrame:
    """Apply the same one-hot encoding and column order used for training."""
    new_row = pd.DataFrame([values])
    encoded = pd.get_dummies(new_row, columns=["Sex", "Embarked"], dtype=int)
    return encoded.reindex(columns=model.feature_names_in_, fill_value=0)


with tab_predict:
    st.subheader("Enter passenger details")
    st.write("Complete every field, then submit the form to estimate the passenger's survival outcome.")

    with st.form("titanic_prediction_form"):
        left, middle, right = st.columns(3)

        pclass = left.selectbox(
            "Passenger class",
            options=[1, 2, 3],
            index=None,
            format_func=lambda value: {
                1: "1st class (1)",
                2: "2nd class (2)",
                3: "3rd class (3)",
            }[value],
        )
        sex = middle.selectbox("Sex", options=["female", "male"], index=None)
        embarked = right.selectbox(
            "Port of embarkation",
            options=["C", "Q", "S"],
            index=None,
            format_func=lambda value: {
                "C": "Cherbourg (C)",
                "Q": "Queenstown (Q)",
                "S": "Southampton (S)",
            }[value],
        )

        age = left.number_input(
            "Age (years)", min_value=0.0, value=None, step=1.0, format="%.1f"
        )
        sibsp = middle.number_input(
            "Siblings / spouses aboard", min_value=0, value=None, step=1
        )
        parch = right.number_input(
            "Parents / children aboard", min_value=0, value=None, step=1
        )
        fare = left.number_input(
            "Fare paid", min_value=0.0, value=None, step=1.0, format="%.2f"
        )

        submitted = st.form_submit_button("Predict survival", use_container_width=True)

    values = {
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked,
    }
    ready = submitted and all(value is not None for value in values.values())

    if submitted and not ready:
        st.error("Please fill in every field before requesting a prediction.")
    elif ready:
        if not MODEL_PATH.exists():
            st.error("The trained model is not available. Run `python train_model.py` first.")
        else:
            model = load_model()
            X_new = prepare_input(values, model)
            prediction = int(model.predict(X_new)[0])
            class_index = list(model.classes_).index(1)
            survival_probability = float(model.predict_proba(X_new)[0][class_index])

            if prediction == 1:
                st.success("Survived")
            else:
                st.success("Did not survive")

            st.metric("Estimated chance of survival", f"{survival_probability:.1%}")
            st.caption(
                "This is a model estimate based on the supplied details, not a guarantee "
                "or a historical certainty for an individual passenger."
            )

    if MODEL_INFO_PATH.exists():
        with st.expander("Model training evaluation"):
            try:
                info = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
                if "accuracy" in info:
                    st.metric("Test accuracy", f"{info['accuracy']:.1%}")
                matrix = info.get("confusion_matrix")
                if matrix:
                    labels = ["Did not survive", "Survived"]
                    matrix_df = pd.DataFrame(
                        matrix,
                        index=[f"Actual: {label}" for label in labels],
                        columns=[f"Predicted: {label}" for label in labels],
                    )
                    st.write("Confusion matrix")
                    st.dataframe(matrix_df, use_container_width=True)
            except (OSError, json.JSONDecodeError, ValueError):
                st.warning("Could not read models/model_info.json.")
