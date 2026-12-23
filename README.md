Titanic Survival Explorer is an interactive Streamlit application for exploring Titanic passenger data, visualizing survival patterns, and predicting passenger survival using a Random Forest machine learning model.

## Project structure

```text
titanic_survival_app/
├── app.py                    # Streamlit app: data, EDA, and prediction
├── train_model.py            # Train/evaluate/save the classifier (run once)
├── requirements.txt
├── README.md
├── data/
│   └── train.csv             # Kaggle training dataset (download separately)
└── models/
    ├── titanic.joblib        # Created by train_model.py
    └── model_info.json       # Created by train_model.py
```

## 1. Get the dataset

Download from Kaggle's **Titanic - Machine Learning from Disaster** competition:

https://www.kaggle.com/competitions/titanic/data

Put the downloaded file here:

```text
data/
```
(Already provided in this repo)

## 2. Create an environment and install packages

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Train and save the model

Run this once from the project folder:

```bash
python train_model.py
```

The script:

1. Loads `data/train.csv`.
2. Fills missing `Age` values with the median and missing `Embarked` values with the mode. It also fills missing `Fare` values with the median if present.
3. Converts `Sex` and `Embarked` into one-hot encoded columns using `pd.get_dummies`.
4. Uses a stratified 80/20 train-test split.
5. Trains a `RandomForestClassifier` and prints accuracy, a classification report, and a confusion matrix.
6. Saves `models/titanic.joblib` and `models/model_info.json`.

The app does not call `.fit()`; it only loads the saved model.

## 4. Run the Streamlit app

```bash
streamlit run app.py
```

The app includes:

- **Sidebar:** filter passengers by class and sex, choose the histogram variable, and download the filtered CSV.
- **Data:** a filtered passenger table.
- **Three metrics:** passenger count, survival rate, and missing-value count.
- **Two EDA chart tabs:** survival rate by passenger class, and Age/Fare distribution by survival outcome. Both include WHY / WHAT / SO WHAT explanations.
- **Prediction tab:** a form for Pclass, Sex, Age, SibSp, Parch, Fare, and Embarked. It validates empty fields and displays `Survived` or `Did not survive`.
- **Bonus:** estimated survival probability using `predict_proba`.
- **Model evaluation:** test accuracy and confusion matrix from the training script.
