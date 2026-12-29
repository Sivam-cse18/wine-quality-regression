# Wine Quality Estimation Using Machine Learning

**WINTER SERIES 2026 – ACE – AI & ML**  
**Problem Statement 7: Wine Quality Estimation**  
**Task:** Regression

## 1. Project Overview

Wine quality is commonly assessed through sensory evaluation by trained individuals. This project explores whether machine learning can estimate a wine's sensory quality score using measurable physicochemical properties such as acidity, residual sugar, chlorides, sulfur dioxide, density, pH, sulphates and alcohol.

The objective is to build a regression model that predicts wine quality and identify the properties that are most useful for prediction.

## 2. Dataset

This project uses the **UCI Wine Quality Dataset**, which contains separate red and white Vinho Verde wine datasets.

**Source:** [UCI Machine Learning Repository – Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)

Files used:
- `winequality-red.csv`
- `winequality-white.csv`

Both files are semicolon-separated and are loaded using `sep=';'`.

| Dataset | Original records | Input features | Target |
|---|---:|---:|---|
| Red wine | 1,599 | 11 physicochemical features | `quality` |
| White wine | 4,898 | 11 physicochemical features | `quality` |

The target `quality` is a sensory score from 0 to 10.

### Combining the datasets

The two datasets are combined into one DataFrame. A `wine_type` column is added to identify each sample as `red` or `white`. This allows the model to learn from both datasets while retaining information about wine type. The combined data initially contains 6,497 records, 11 physicochemical measurements, the `quality` target and the `wine_type` indicator.

## 3. Project Workflow

1. Load the red and white datasets.
2. Inspect data shape, data types and summary statistics.
3. Check missing values and duplicate records.
4. Detect potential outliers using IQR and boxplots.
5. Perform exploratory data analysis (EDA).
6. Engineer additional features.
7. Split the data into training and testing sets.
8. Preprocess numerical and categorical features using a pipeline.
9. Train and compare regression models.
10. Tune selected models using GridSearchCV.
11. Evaluate using MAE, RMSE and R².
12. Interpret feature importance.
13. Save the trained pipeline using Joblib and demonstrate inference.

## 4. Data Processing and Cleaning

Initial inspection includes dataset shape, column data types, missing-value counts, duplicate-row counts, descriptive statistics and feature value ranges.

Exact duplicate records are removed in the primary modelling dataset after adding the wine-type indicator. This reduces the chance of identical records appearing in both training and test partitions.

Potential outliers are identified using the Interquartile Range (IQR) method and visualized using boxplots. They are not automatically removed because extreme physicochemical measurements may be genuine observations rather than incorrect data.

## 5. Exploratory Data Analysis

The notebook includes:
- Wine quality score distribution.
- Distributions of physicochemical features.
- Red and white wine comparisons.
- Boxplots for potential outlier inspection.
- Correlation heatmap.
- Relationships between physicochemical measurements and quality.

These visualizations help identify differences between wine types, the distribution of quality scores and possible relationships between wine chemistry and quality. Correlation indicates association, not causation.

## 6. Feature Engineering

Two additional features are created.

### Total acidity

```python
total_acidity = fixed_acidity + volatile_acidity + citric_acid
```

This combines three acidity measurements into one feature.

### Bound sulfur dioxide

```python
bound_sulfur_dioxide = max(
    total_sulfur_dioxide - free_sulfur_dioxide,
    0
)
```

This estimates the portion of total sulfur dioxide that is not free, based on the supplied measurements. The engineered features are evaluated as model inputs rather than assumed to improve performance.

## 7. Preprocessing

The project uses Scikit-learn's `ColumnTransformer` and `Pipeline`.

- **Numerical features:** median imputation followed by standardization using `StandardScaler`.
- **Categorical feature:** `wine_type` is imputed using the most frequent category and encoded using `OneHotEncoder(handle_unknown='ignore')`.

The train-test split is performed before fitting preprocessing steps. Preprocessing is inside the pipeline, so transformations are fitted on training data within each cross-validation fold. This helps prevent data leakage.

The data is divided into 80% training and 20% testing sets, using a fixed random state for reproducibility.

## 8. Machine Learning Models

The following regression algorithms are compared:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Decision Tree Regressor
5. Random Forest Regressor
6. Gradient Boosting Regressor
7. Extra Trees Regressor
8. Support Vector Regression (SVR)

Five-fold cross-validation is used to compare baseline models. Random Forest and Gradient Boosting are further optimized using `GridSearchCV`.

The final model is selected using training cross-validation RMSE. The test set is reserved for final evaluation.

## 9. Model Evaluation

Models are evaluated on unseen test data using:

| Metric | Meaning | Preferred result |
|---|---|---|
| MAE | Average absolute difference between actual and predicted scores | Lower |
| RMSE | Error metric that penalizes larger errors more strongly | Lower |
| R² | Variation in the target explained by the model relative to a mean-only baseline | Higher |

### Final test results

After running the notebook, copy the actual values from its final unseen-test evaluation table into this section. Do not insert estimated or example values.

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Linear Regression | Add result | Add result | Add result |
| Ridge | Add result | Add result | Add result |
| Lasso | Add result | Add result | Add result |
| Decision Tree | Add result | Add result | Add result |
| Random Forest | Add result | Add result | Add result |
| Gradient Boosting | Add result | Add result | Add result |
| Extra Trees | Add result | Add result | Add result |
| SVR | Add result | Add result | Add result |
| Tuned Random Forest | Add result | Add result | Add result |
| Tuned Gradient Boosting | Add result | Add result | Add result |

**Selected model:** Add the model selected using the lowest training cross-validation RMSE.  
**Selected model test MAE:** Add result.  
**Selected model test RMSE:** Add result.  
**Selected model test R²:** Add result.

The notebook also produces actual-versus-predicted, residual and prediction-error distribution plots, as well as performance metrics by wine type.

## 10. Feature Importance

Permutation importance is calculated on the held-out test set. It estimates how much model performance changes when each feature is shuffled.

Use the feature-importance chart generated by the notebook to identify the most useful features in the selected model.

**Top features from this experiment:**
1. Add feature and observation.
2. Add feature and observation.
3. Add feature and observation.

Feature importance indicates predictive usefulness in this model. It does not prove that a feature directly causes wine quality to increase or decrease.

## 11. Model Saving and Inference

The selected preprocessing-and-model pipeline is saved using Joblib at:

```text
artifacts/wine_quality_pipeline.joblib
```

The notebook includes a `predict_wine_quality()` function. It accepts a dictionary containing the physicochemical measurements and `wine_type`, creates the engineered features and returns the estimated quality score.

## 12. How to Run the Project

### Requirements

- Python 3.10 or later
- Jupyter Notebook or Google Colab

Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
```

### Run in Google Colab

1. Open the notebook in Google Colab.
2. Upload `winequality-red.csv` and `winequality-white.csv`.
3. Set `DATA_DIR` to the directory containing both files. If uploaded directly to Colab's `/content` directory, use:

```python
DATA_DIR = '/content'
```

4. Run the notebook cells in order.

### Run locally

Keep the notebook and both CSV files in the same directory and set:

```python
DATA_DIR = '.'
```

Example structure:

```text
wine-quality-estimation/
├── Wine_Quality_Estimation.ipynb
├── README.md
├── winequality-red.csv
├── winequality-white.csv
└── artifacts/
```

## 13. Key Findings

Complete this section using the actual notebook outputs:

- Describe the main pattern in the quality-score distribution.
- State one important difference observed between red and white wines.
- Mention the selected model and its test metrics.
- Identify the three most important features from permutation importance.
- Mention one limitation shown by the evaluation or diagnostic plots.

Do not assume a feature has a positive or negative effect without checking the model outputs and plots.

## 14. Limitations and Future Scope

### Limitations

- Quality scores are based on sensory evaluation and may contain subjective variation.
- Quality scores are not evenly distributed.
- The dataset represents Vinho Verde wines and may not generalize to every wine variety or region.
- Predictions are estimates and should not replace expert sensory evaluation.
- Correlation and feature importance do not establish causality.

### Future scope

- Compare separate red-wine and white-wine models with the combined model.
- Explore ordinal classification as an alternative formulation.
- Test additional feature-engineering approaches.
- Validate the model on an independent dataset.
- Develop a simple Streamlit application for interactive predictions.

## 15. References

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). **Modeling wine preferences by data mining from physicochemical properties.** *Decision Support Systems, 47*(4), 547–553.

https://doi.org/10.1016/j.dss.2009.05.016

Dataset: UCI Machine Learning Repository, Wine Quality.  
https://archive.ics.uci.edu/dataset/186/wine+quality

---

## 16. Project Information

- **Workshop:** WINTER SERIES 2026 – ACE – AI & ML
- **Problem Statement:** 7 – Wine Quality Estimation
- **Project Type:** Individual Machine Learning Project
- **Programming Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn and Joblib
- **Task:** Regression
