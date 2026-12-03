# House Price Prediction using Python

Predicting residential house prices with regression models (Linear Regression, Random Forest, Gradient Boosting) and finding which features drive the price.

## Problem Statement
Property prices depend on many factors. This project analyzes housing data to identify the key drivers of price and compares machine learning models for predicting it.

## Dataset
- Source: dataset provided for a college coding competition
- 545 properties, 13 columns
- Target: `price`
- Features: area, bedrooms, bathrooms, stories, parking, mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea, furnishingstatus

## Tools Used
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Jupyter Notebook

## Approach
1. Data checks: missing values, duplicates, data types, unique values
2. Encoding: one-hot encoding of 7 categorical columns
3. EDA: price analysis by bedrooms, bathrooms and stories; correlation heatmap; scatter plots and bar charts
4. Modeling: 80/20 train-test split (436 train, 109 test rows)
5. Models: Linear Regression, Random Forest, Gradient Boosting
6. Tuning: GridSearchCV (5-fold cross-validation) on Random Forest and Gradient Boosting
7. Evaluation: RMSE, R² and MAE

## Problems Faced and Solutions
| Problem | Solution |
|---|---|
| Categorical columns (yes/no, furnishing status) cannot be used by models directly | Applied one-hot encoding with `drop_first=True` to avoid duplicate information |
| Unsure which model suits the data | Trained three models and compared them on the same test set using RMSE and R² |
| Needed to check whether tuning improves results | Used GridSearchCV with cross-validation and compared tuned vs default models |
| Small dataset (545 rows) | Used a fixed `random_state` and cross-validation for reliable comparison |

## Key Insights
- **Area** is the strongest price driver: highest correlation with price (0.54) and about 49% importance in the Random Forest model.
- **Bathrooms** come next (correlation 0.52). Houses with 2 bathrooms average about 6.2M versus about 4.2M for 1 bathroom.
- **Air conditioning** has a clear positive link with price (correlation 0.45).
- **Stories** matter: 4-story houses average about 7.2M versus about 4.2M for 1-story houses.
- **Unfurnished** houses show a negative correlation with price (-0.28).

## Model Results
| Model | RMSE | R² |
|---|---|---|
| Gradient Boosting | 1,301,271 | 0.665 |
| Linear Regression | 1,324,507 | 0.653 |
| Random Forest | 1,391,619 | 0.617 |
| Tuned Gradient Boosting | 1,392,108 | 0.617 |
| Tuned Random Forest | 1,437,321 | 0.591 |

**Best model: Gradient Boosting (R² = 0.665).** Hyperparameter tuning did not improve test performance. Linear Regression performed almost as well, which suggests the relationships in this small dataset are largely linear.

## Limitations and Next Steps
- Only 545 records, so results can vary with a different split.
- No location or age-of-property data, which usually affect price.
- Next: try feature engineering (e.g., price per sq ft) and log-transform of price.

## Files
- `housingpp.ipynb`: full analysis and models

## How to Run
1. Install: `pip install pandas numpy matplotlib scikit-learn jupyter`
2. Place the dataset CSV in the same folder as the notebook
3. Open `housingpp.ipynb` and run all cells
