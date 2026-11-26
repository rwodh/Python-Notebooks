# Machine Learning Lab

Regression and classification on a survey of student mental health at Bangladeshi universities. The survey has 600 responses and 16 columns, including age, CGPA, financial stress, depression and anxiety.

| Notebook | Description |
|----------|-------------|
| [Student_Mental_Health_Analysis](Student_Mental_Health_Analysis.ipynb) | **Submitted assignment.** It uses a selected set of features. In Google Colab it asks you to upload the CSV; run locally, it reads the CSV from this folder. |
| [Student_Mental_Health_Analysis_All_Features](Student_Mental_Health_Analysis_All_Features.ipynb) | An earlier version that label-encodes every column and uses all features. It reads the CSV from the working directory. |

## Models

**Regression (predicting CGPA):**

1. Simple linear regression (age only)
2. Multiple linear regression
3. Ridge regression
4. LASSO regression
5. Elastic Net regression
6. Polynomial regression (degree 2)
7. GAM spline regression with `pygam`, used instead of MARS because `py-earth` no longer works with current Python

**Classification (predicting depression):** logistic regression, with a classification report.

The notebooks compare the models by RMSE and R², with charts. All R² scores are close to zero: these survey answers can't predict CGPA well.

## Dataset

[bangladesh_renowned_university_student_Mental_health.csv](bangladesh_renowned_university_student_Mental_health.csv) has 600 survey responses and 16 columns. Both notebooks read it from this folder.

## Notes on fixes

- **Running outside Colab:** the submitted notebook imported `google.colab`, which exists only in Google Colab, so it stopped with `ModuleNotFoundError` anywhere else. The import is now optional. The notebook still uploads the file in Colab and reads the local CSV everywhere else.
- **Missing values:** both notebooks used `df["col"].fillna(..., inplace=True)`. Newer pandas versions ignore that form, so missing ages and CGPAs would silently stay empty. The result is now assigned back to the column (`df["col"] = df["col"].fillna(...)`).

Both notebooks were re-run after the fixes, and every result is the same as in the originally submitted version.

Requirements: `pandas`, `numpy`, `scikit-learn`, `pygam`, `matplotlib`, `seaborn`.
