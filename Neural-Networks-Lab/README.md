# Neural Networks Lab

[Lab_3_Loan_Approval_Data_Analysis.ipynb](Lab_3_Loan_Approval_Data_Analysis.ipynb) explores and visualises a loan approval dataset to prepare it for a classification model.

## What's covered

- **Exploration:** `info()`, `describe()`, value counts, and outliers such as an age of 144 and an income of 7.2 million
- **Data quality:** checks for missing values and duplicate rows
- **Aggregation with `groupby`:** income, work experience and loan intent by education level, and interest rate by loan amount
- **Encoding:** maps gender, education and previous defaults to short codes or 0/1
- **Visualisation:** box plots, histograms with KDE, count plots, pie charts and a correlation heatmap

## Dataset

[loan_data.csv](loan_data.csv) has 45,000 rows and 14 columns, including age, gender, education, income, loan amount, interest rate, credit score and `loan_status` (1 = approved, 0 = rejected). It's the Kaggle dataset [Loan Approval Classification Data](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data), a synthetic dataset based on the Credit Risk dataset.

Requirements: `pandas`, `numpy`, `matplotlib`, `seaborn`.
