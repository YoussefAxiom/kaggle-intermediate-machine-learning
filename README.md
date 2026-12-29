# A model you can trust: pipelines, cross-validation and data leakage

Built while working through the Kaggle Learn **Intermediate Machine Learning** course. The four ideas the course is about are all in the code:

1. Missing values are handled inside the model pipeline, not by hand before it.
2. Categorical columns are encoded inside the same pipeline.
3. The score comes from 5-fold cross-validation, not one lucky split.
4. A leaked feature is added on purpose to show a score that looks great and means nothing.

**Course:** [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning) on Kaggle Learn, completed 29 December 2026.
**Certificate:** [verify it](https://www.kaggle.com/learn/certification/youssefahmed8908/intermediate-machine-learning) · [image](certificate/certificate.png)

## What it does

- Loads the California housing set that ships with scikit-learn: 20,640 districts, 1990 census values
- Adds one categorical column (`Coastal`) so the encoding step has real work
- Blanks 2,064 cells in `AveBedrms` and `AveOccup` on purpose, so the imputer is exercised
- Builds one `Pipeline`: median imputation → standard scaling → model
- Scores linear regression and gradient boosting with `KFold(n_splits=5)` and mean absolute error
- Checks the winner on a 25% hold-out
- Re-runs the cross-validation with a feature derived from the target, to show what leakage does to a score

## Files

| File | What it is |
| --- | --- |
| `housing_pipeline.py` | The whole program |
| `run-output.txt` | The output of the run below |
| `requirements.txt` | pandas, numpy, scikit-learn |

## Run it

```bash
pip install -r requirements.txt
python3 housing_pipeline.py
```

The first run downloads the California housing data through scikit-learn, about 2 MB, and caches it locally.

## Output of the last run

```
rows: 20640  features after encoding: 8
cells left empty on purpose: 2064

linear regression MAE: 0.578 (+/- 0.005 across the 5 folds)
gradient boosting MAE: 0.472 (+/- 0.005 across the 5 folds)

best model is off by about 47 thousand dollars per district on average
hold-out MAE on 0.478

with the leaked price bucket added, MAE drops to 0.111 - which is the leak talking, not the model
```

## What the numbers mean

The target is in hundreds of thousands of dollars, so an MAE of 0.472 is about 47,000 dollars of error per district on average. Gradient boosting beats linear regression by 0.106, and the fold-to-fold spread is only 0.005, so the gap is real and not noise. The hold-out score of 0.478 lands next to the cross-validated 0.472, which is what a model that is not overfitting its folds looks like.

The last line is the point of the exercise. Bucketing the price into ten bins and feeding that bucket back in as a feature drops the error to 0.111. The model did not get better; the answer was handed to it. In a real project that column would be caught in review, not shipped.

## Data

California housing, from the 1990 census, bundled with scikit-learn. No personal data about anyone living.

## Interview question

**You added a leaked feature on purpose. What did the score do, and why is that the most useful result in the repository?**

It jumped, because the feature was derived from the target - the model was being asked to predict something it had already been told. That is the useful part: a suspiciously good score is a symptom to investigate, not a result to publish. The pipeline and the 5-fold cross-validation are the defences; the leak is the demonstration of what happens without them.

## Interview question: what is data leakage, and how do you catch it?

Leakage is any information in the training data that will not be available at prediction time, or that was computed using the target. It shows up as a score that is too good: here a feature derived from the target lifted the cross-validated score immediately, which is the tell. The practical defences are structural rather than clever - fit imputers and encoders inside the pipeline so they only ever see the training fold, split before you compute anything, and be suspicious of any feature that is only known after the event you are predicting. The demonstration in `housing_pipeline.py` adds a leaked feature on purpose so the size of the lie is visible.
