# Ominimo data science assignment

Malek Zitouni

## Contents

- `business-assignment/business_assignment.ipynb`: Exercise 1. One function, `pricing_enforcement`, that finds broken price orders (product, variant, deductible) and fixes them by raising the richer or lower-deductible price, with an explanation for each change. The assumptions are written at the top of the notebook.
- `claims-forecasting/`: Exercise 2, run in order:
  1. `01_data_preparation.ipynb`: downloads and cleans the data, caps extreme values, saves a fixed 80/20 split.
  2. `02_exploration.ipynb`: missing values, distributions, outliers, effects and interactions.
  3. `03_modelling.ipynb`: Poisson GLM and XGBoost (Poisson objective, exposure as offset), tuned with 3-fold cross-validation, compared on the test set.
  4. `04_error_analysis.ipynb`: the 10 largest residuals, hypotheses, and a check of how exposure affects the model.
  5. `05_interpretation.ipynb`: feature importance, shape of effects, recommendations.

The notebooks already contain their outputs, so they can be read without running anything.

## How to run

```
pip install pandas numpy scikit-learn xgboost matplotlib joblib jupyter
cd claims-forecasting
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 0*.ipynb
```

Notebook 01 downloads the data from the ds-careers-ominimo repository (the zip is read in memory, nothing is stored) into `claims-forecasting/data/`. Notebooks 03 to 05 use files written to `claims-forecasting/outputs/`, so they must be run in order. Notebook 03 takes about 15 minutes on 2 CPU cores because of the XGBoost search; the others take under a minute each. The business notebook only needs Python.

## Main findings

- XGBoost reduces the test Poisson deviance by 8.8% against a constant rate, the GLM by 5.5%. Both are calibrated in total.
- The model under-predicts short-exposure policies and over-predicts long ones. Claims are not proportional to exposure in this data (notebook 04), and this matters more than the ten largest residuals.
