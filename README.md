# Workforce Attrition Analysis

This project uses a synthetic IBM HR dataset to look at which job-related factors are associated with higher attrition and to compare two simple classification models.

![Workforce attrition dashboard](HR_Attrition_Dashboard.png)

## Dataset

Source: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

The dataset contains 1,470 employee records and 35 original fields.

## What I Did

I first checked the data for missing values and duplicate rows. There were none.

I then compared attrition rates across factors such as overtime, business travel, tenure, job role, satisfaction, and income group.

For the modeling part, I built balanced logistic regression and random forest pipelines and compared them using accuracy, precision, recall, F1 score, and ROC AUC.

I did not use age, gender, or marital status as predictive features. I also removed the employee ID and fields that had no variation.

## What I Found

- Overall attrition was 16.12%, or 237 of 1,470 employees.
- Employees working overtime had 30.53% attrition compared with 10.44% without overtime.
- Frequent travelers had 24.91% attrition compared with 8.00% for employees who did not travel.
- Employees in their first 0 to 1 years at the company had 34.88% attrition compared with 8.13% for employees with 11 or more years.
- Sales Representatives had the highest job-role attrition rate at 39.76%.

## Model Comparison

Balanced logistic regression:
- Accuracy: 0.764
- Precision: 0.370
- Recall: 0.678
- F1: 0.479
- ROC AUC: 0.806

Balanced random forest:
- Accuracy: 0.829
- Recall: 0.203
- ROC AUC: 0.777

The random forest had higher overall accuracy, but it missed far more attrition cases. Because attrition is the smaller class, I did not want to judge the models by accuracy alone. Logistic regression had the stronger ROC AUC and much better recall, so I chose it as the better model for this project.

## Tools Used

Python, pandas, scikit-learn, Jupyter Notebook, and Excel

## Important Note

This is a synthetic dataset. I included the model to show my preprocessing and model-evaluation process. I would not use this model to make real hiring, firing, pay, promotion, or scheduling decisions.

## Files

- `HR_Attrition_Analysis.ipynb` contains the full notebook.
- `hr_attrition_analysis.py` is a standalone version of the analysis.
- `HR_Attrition_Dashboard.xlsx` contains the finished dashboard and supporting tables.
- `exports/` contains the analysis and model outputs used for checks.
