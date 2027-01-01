# Wine Quality Estimation Using Machine Learning

**WINTER SERIES 2026 -- ACE AI & ML**\
**Problem Statement 7: Wine Quality Estimation**\
**Task: Regression**

## 1. Project Overview

Wine quality is commonly assessed by trained individuals through sensory
evaluation. This project explores how machine learning can estimate wine
quality using measurable physicochemical properties.

The objective is to build and evaluate regression models that predict
the numerical quality score of red and white wines using their chemical
properties.

This project uses the UCI Wine Quality dataset and combines the red and
white wine records into one dataset.

## 2. Objectives

-   Understand and explore the Wine Quality dataset.
-   Clean and prepare the data for machine learning.
-   Visualize wine quality distributions and relationships between
    features.
-   Train and compare regression algorithms.
-   Evaluate model performance using MAE, RMSE, and R².
-   Identify important features using permutation importance.
-   Save the selected trained model for later use.

## 3. Dataset

**Source:** [UCI Machine Learning Repository -- Wine
Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)

The project uses two CSV files:

-   `winequality-red.csv`
-   `winequality-white.csv`

The files are semicolon-separated CSV files. The notebook loads both
datasets, adds a `wine_type` column (`red` or `white`), and combines
them.

  Dataset                  Number of records
  ---------------------- -------------------
  Red wine                             1,599
  White wine                           4,898
  **Combined dataset**             **6,497**

The combined dataset contains 12 input features, including
physicochemical measurements and wine type, and one target column named
`quality`.

After duplicate records were removed and the target values were checked,
the cleaned dataset contained **5,320 records**.

## 4. Technologies and Libraries

-   Python
-   Jupyter Notebook / Google Colab
-   Pandas -- data handling and analysis
-   NumPy -- numerical operations
-   Matplotlib -- data visualization
-   Seaborn -- statistical plots
-   Scikit-learn -- preprocessing, regression models, cross-validation,
    and evaluation
-   Joblib -- saving the trained model

## 5. Project Workflow

The notebook follows these steps:

1.  Import the required libraries and set a reproducible random state.
2.  Load and combine the red and white wine datasets.
3.  Inspect the dataset, data types, summary statistics, missing values,
    and duplicates.
4.  Clean duplicate records and check the target column.
5.  Explore the distribution of quality scores and wine types.
6.  Compare red and white wine quality using visualizations.
7.  Examine relationships between numerical features using a correlation
    heatmap.
8.  Separate input features (`X`) from the target (`y`).
9.  Split the data into training and testing sets.
10. Train three regression models and compare their cross-validation
    performance.
11. Evaluate each model on the unseen test dataset.
12. Visualize model performance and sample predictions.
13. Calculate permutation feature importance.
14. Summarize the findings and save the selected model.

## 6. Data Preparation

The notebook combines the two wine datasets and adds `wine_type` as a
categorical input feature.

The target variable is:

-   `quality` -- the numerical wine quality score.

The input variables include acidity, sugar, chlorides, sulfur dioxide,
density, pH, sulphates, alcohol, and wine type.

A preprocessing pipeline is used to prepare numerical and categorical
features. The data is split into:

-   **80% training data**
-   **20% testing data**

The random state is set to `42` to make the split reproducible.

## 7. Exploratory Data Analysis (EDA)

The notebook uses visualizations and summary statistics to understand
the dataset.

The main EDA activities include:

-   Quality score distribution using a count plot.
-   Red and white wine record distribution.
-   Quality comparison between red and white wines using a box plot.
-   Correlation heatmap for numerical features.
-   Average quality score comparison by wine type.

### Key EDA observations

-   Quality score **6** is the most frequent score.
-   The average quality score in the cleaned dataset is approximately
    **5.80**.
-   Average red wine quality: **5.62**.
-   Average white wine quality: **5.85**.

These are descriptive observations from the dataset; they do not imply
that wine type or any individual feature causes a particular quality
score.

## 8. Regression Models

Three regression algorithms are trained and compared:

1.  **Linear Regression** -- a basic model that estimates the
    relationship between input features and quality.
2.  **Decision Tree Regressor** -- a tree-based model that learns
    decision rules from the data.
3.  **Random Forest Regressor** -- an ensemble model that combines
    multiple decision trees to improve prediction performance.

Three-fold cross-validation is used on the training data. The model with
the lowest cross-validation RMSE is selected.

## 9. Cross-Validation Results

  Model                 Cross-Validation RMSE
  ------------------- -----------------------
  Random Forest                    **0.7096**
  Linear Regression                    0.7356
  Decision Tree                        0.9014

**Selected model: Random Forest**

Random Forest achieved the lowest cross-validation RMSE among the three
models.

## 10. Final Test Results

The models are evaluated on the separate test dataset, which was not
used to fit them.

  Model                   Test MAE    Test RMSE      Test R²
  ------------------- ------------ ------------ ------------
  Random Forest         **0.5138**   **0.6683**   **0.4059**
  Linear Regression         0.5602       0.7208       0.3090
  Decision Tree             0.6368       0.8586       0.0195

### Selected model performance

**Random Forest Regressor**

-   Test MAE: **0.5138**
-   Test RMSE: **0.6683**
-   Test R²: **0.4059**

The Random Forest model was selected based on its lowest training
cross-validation RMSE. Its test metrics are reported separately above.

### Understanding the metrics

-   **MAE (Mean Absolute Error):** The average absolute difference
    between actual and predicted quality scores. Lower is better.
-   **RMSE (Root Mean Squared Error):** Measures prediction error while
    giving larger errors more influence. Lower is better.
-   **R² (Coefficient of Determination):** Indicates how much of the
    variation in the target is explained by the model. A higher value is
    generally better.

## 11. Feature Importance

Permutation importance is used to estimate how much each feature
contributes to the selected model's predictive performance. It measures
the change in model performance when a feature's values are shuffled.

### Top three important features

  Feature                 Permutation Importance
  --------------------- ------------------------
  Alcohol                             **0.2103**
  Volatile acidity                    **0.0712**
  Free sulfur dioxide                 **0.0697**

Alcohol has the highest permutation importance in this evaluation,
followed by volatile acidity and free sulfur dioxide.

These values indicate predictive importance for this fitted model and
dataset. They should not be interpreted as proof of causation.

## 12. Visualizations and Prediction Analysis

The notebook includes:

-   Wine quality score distribution.
-   Red and white wine record counts.
-   Quality score comparison by wine type.
-   Correlation heatmap.
-   Model comparison using test RMSE.
-   Actual versus predicted quality plot.
-   Permutation feature importance chart.
-   A table showing sample actual and predicted quality scores.

These outputs help interpret the model's performance and understand
where predictions differ from actual values.

## 13. Key Findings

-   Quality score 6 is the most common score in the cleaned dataset.
-   White wines have a slightly higher average quality score (5.85) than
    red wines (5.62) in this dataset.
-   Random Forest achieved the lowest cross-validation RMSE (0.7096) and
    was selected.
-   The selected model achieved a test MAE of 0.5138, RMSE of 0.6683,
    and R² of 0.4059.
-   Alcohol, volatile acidity, and free sulfur dioxide were the top
    three features according to permutation importance.

## 14. Limitations

-   Wine quality scores are based on subjective sensory evaluations.
-   The model uses physicochemical properties and does not directly
    measure human taste, aroma, or preference.
-   The model's performance is limited by the available dataset and the
    selected algorithms and settings.
-   Feature importance indicates predictive usefulness, not a causal
    relationship.
-   The test R² shows that a substantial portion of quality-score
    variation remains unexplained.

## 15. How to Run the Project

### Option A: Google Colab

1.  Open the notebook `wine_quality_eda_and_modeling.ipynb` in Google
    Colab.
2.  Run the notebook cells in order.
3.  If the CSV files are not found automatically, upload both
    `winequality-red.csv` and `winequality-white.csv` when prompted.
4.  Use **Runtime → Run all** to execute the complete notebook.
5.  Review the EDA plots, model comparison, feature importance, and
    final findings.

### Option B: Local Jupyter Notebook

1.  Install Python.

2.  Download or clone this repository.

3.  Install the required libraries:

    ``` bash
    pip install -r requirements.txt
    ```

4.  Place both dataset CSV files in the notebook folder or in a `data/`
    folder.

5.  Start Jupyter Notebook:

    ``` bash
    jupyter notebook
    ```

6.  Open `wine_quality_eda_and_modeling.ipynb` and run the cells from
    top to bottom.

The notebook checks common locations (`.`, `/content`, `/content/data`,
and `./data`) before requesting file uploads in Google Colab.

## 16. Saved Model

At the end of the notebook, the selected preprocessing-and-model
pipeline is saved as:

`wine_quality_model.joblib`

This file can be loaded later using Joblib:

``` python
import joblib

model = joblib.load("wine_quality_model.joblib")
```

The saved pipeline includes the preprocessing steps and trained Random
Forest model.

## 17. Repository Structure

``` text
wine-quality-regression/
│
├── wine_quality_eda_and_modeling.ipynb
├── winequality-red.csv              # Add dataset file
├── winequality-white.csv            # Add dataset file
├── wine_quality_model.joblib         # Optional generated model
├── requirements.txt
├── .gitignore
└── README.md
```

If the dataset files or saved model are not committed to the repository,
download the datasets from the UCI source and run the notebook to
generate the model file.

## 18. Conclusion

This project demonstrates an end-to-end machine learning workflow for
estimating wine quality using physicochemical properties. The red and
white wine datasets were combined, explored, cleaned, and prepared for
regression.

Three regression algorithms were trained and evaluated. Random Forest
was selected because it achieved the lowest cross-validation RMSE among
the models tested. Its test RMSE was 0.6683 and its test R² was 0.4059.

The project also demonstrates how data visualization, model evaluation,
and permutation feature importance can help explain machine learning
results.

## 19. Reference

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).
*Modeling wine preferences by data mining from physicochemical
properties*. Decision Support Systems, 47(4), 547--553.

Dataset: [UCI Machine Learning Repository -- Wine
Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)

------------------------------------------------------------------------

**Project:** Wine Quality Estimation Using Machine Learning\
**Course:** WINTER SERIES 2026 -- ACE AI & ML\
**Problem Statement:** 7 -- Wine Quality Estimation\
**Task:** Regression
