# Task 2: Real Estate Housing Price Prediction (Ridge & Lasso Regression)

Predicting `median_house_value` for 20,640 California districts (1990 census), comparing **OLS**, **Ridge (L2)** and **Lasso (L1)** regression.

**Notebook:** [housing_regression.ipynb](housing_regression.ipynb). It was run from top to bottom, so all outputs and plots are visible on GitHub.

## What it does

1. Loads [data/housing.csv](data/housing.csv), the California Housing version with the `ocean_proximity` category and 207 missing `total_bedrooms` values (from [ageron/handson-ml2](https://github.com/ageron/handson-ml2))
2. Engineers ratio features (rooms per household and similar) and an interaction feature, `median_income × rooms_per_household`
3. Draws a correlation heatmap and uses VIF to deal with multicollinearity, dropping the district totals that are 0.86 to 0.98 correlated
4. Builds one pipeline: median imputation, `StandardScaler` for numeric columns, `OneHotEncoder` for `ocean_proximity`
5. Fits OLS, and tunes Ridge and Lasso over 20 alpha values each with `GridSearchCV` (5-fold CV)
6. Compares RMSE, MAE and R² on an 80/20 test split, and plots predicted vs actual values and the residual distributions

## Results (4,128 test districts)

| Model | Best alpha | RMSE | MAE | R² |
|---|---|---|---|---|
| OLS | - | 71,649 | 51,567 | 0.6082 |
| Ridge (L2) | 1.44 | 71,661 | 51,578 | 0.6081 |
| Lasso (L1) | 12.7 | 71,671 | 51,581 | 0.6080 |

All three models explain about 61% of the variance. Regularisation barely changes the result: with 16,512 training rows, 13 features and the worst multicollinearity already removed, OLS doesn't overfit. Its effect shows on the rare `ISLAND` category (5 districts), whose coefficient Ridge and Lasso shrink from +140k to +103k and +87k. The residual plots show what a linear model can't capture: the census price cap at $500,001, and errors that grow with price.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook housing_regression.ipynb
```
