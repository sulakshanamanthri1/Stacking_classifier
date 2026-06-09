import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier
)

from sklearn.linear_model import LogisticRegression


def load_data():

    df = sns.load_dataset("titanic")

    df = df[
        [
            "pclass",
            "sex",
            "age",
            "sibsp",
            "parch",
            "fare",
            "embarked",
            "survived"
        ]
    ]

    df = df.dropna()

    return df


def preprocess_data(df):

    X = df.drop("survived", axis=1)

    y = df["survived"]

    categorical_cols = [
        "sex",
        "embarked"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_cols
            )
        ],
        remainder="passthrough"
    )

    return X, y, preprocessor


def train_model():

    df = load_data()

    X, y, preprocessor = preprocess_data(df)

    base_models = [

        (
            "rf",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        ),

        (
            "gb",
            GradientBoostingClassifier(
                n_estimators=100,
                random_state=42
            )
        )
    ]

    stacking_model = StackingClassifier(

        estimators=base_models,

        final_estimator=LogisticRegression(
            max_iter=1000
        )
    )

    model = Pipeline([

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            stacking_model
        )
    ])

    model.fit(X, y)

    return model