"""A model you can trust: pipelines, cross-validation and data leakage.

Built while working through the Kaggle Learn "Intermediate Machine Learning"
course. The course's four ideas are all here:

1. Missing values are handled inside the model pipeline, not by hand.
2. Categorical columns are one-hot encoded inside the same pipeline.
3. The score comes from k-fold cross-validation, not one lucky split.
4. A leaked feature is shown to score better than it deserves.

The data is the California housing set that ships with scikit-learn: 20,640
districts, real 1990 census values, no download needed.

Run it with:  python3 housing_pipeline.py
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "MedHouseValue"


def load_frame():
    bunch = fetch_california_housing(as_frame=True)
    frame = bunch.frame.copy()
    frame = frame.rename(columns={"MedHouseVal": TARGET})
    # One categorical column, so the encoding step has something to do.
    frame["Coastal"] = np.where(frame["Longitude"] > -120, "coast", "inland")
    # Punch holes in two numeric columns to exercise the imputer.
    rng = np.random.default_rng(0)
    for column in ["AveBedrms", "AveOccup"]:
        holes = rng.choice(len(frame), size=len(frame) // 20, replace=False)
        frame.loc[holes, column] = np.nan
    return frame


def build_pipeline(model):
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def main():
    frame = load_frame()
    numeric = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]
    X = pd.concat(
        [frame[numeric], pd.get_dummies(frame["Coastal"], prefix="Coastal")], axis=1
    )
    y = frame[TARGET]

    print(f"rows: {len(frame)}  features after encoding: {X.shape[1]}")
    print(f"cells left empty on purpose: {int(frame[numeric].isna().sum().sum())}")

    cv = KFold(n_splits=5, shuffle=True, random_state=0)

    linear = build_pipeline(LinearRegression())
    linear_scores = -cross_val_score(linear, X, y, cv=cv, scoring="neg_mean_absolute_error")
    print(f"\nlinear regression MAE: {linear_scores.mean():.3f} "
          f"(+/- {linear_scores.std():.3f} across the 5 folds)")

    boosted = build_pipeline(GradientBoostingRegressor(random_state=0))
    boosted_scores = -cross_val_score(boosted, X, y, cv=cv, scoring="neg_mean_absolute_error")
    print(f"gradient boosting MAE: {boosted_scores.mean():.3f} "
          f"(+/- {boosted_scores.std():.3f} across the 5 folds)")

    # The house price is in hundreds of thousands of dollars, so the MAE is too.
    print(f"\nbest model is off by about {boosted_scores.mean() * 100:.0f} thousand dollars "
          f"per district on average")

    train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)
    boosted.fit(train_X, train_y)
    holdout = np.abs(boosted.predict(val_X) - val_y).mean()
    print(f"hold-out MAE on 25% of the rows: {holdout:.3f}")

    # Data leakage: a feature that is derived from the target.
    leaky = X.copy()
    leaky["PriceBucket"] = pd.cut(y, bins=10, labels=False)
    leaky_scores = -cross_val_score(
        build_pipeline(GradientBoostingRegressor(random_state=0)), leaky, y,
        cv=cv, scoring="neg_mean_absolute_error",
    )
    print(f"\nwith the leaked price bucket added, MAE drops to "
          f"{leaky_scores.mean():.3f} - which is the leak talking, not the model")


if __name__ == "__main__":
    main()
