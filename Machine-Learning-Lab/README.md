# Machine Learning Lab

Regression and classification on a survey of student mental health at Bangladeshi universities. The survey has 600 responses and 16 columns, including age, CGPA, financial stress, depression and anxiety.

| Notebook | Description |
|----------|-------------|
| [Student_Mental_Health_Analysis](Student_Mental_Health_Analysis.ipynb) | **Submitted assignment.** It uses a selected set of features and is built for Google Colab, where it asks you to upload the CSV. |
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

The CSV (`bangladesh_renowned_university_student_Mental_health.csv`) isn't in this repo. To run the notebooks, put it in this folder, or upload it when Colab asks.

Requirements: `pandas`, `numpy`, `scikit-learn`, `pygam`, `matplotlib`, `seaborn`.
