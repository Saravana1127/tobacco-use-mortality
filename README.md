# Tobacco Use and Mortality (2004–2015)

## Objective
Predict the likelihood of **high mortality** using tobacco-use and related indicators (smoking prevalence, affordability, prescriptions, admissions).  
Binary label is created from smoking-attributable deaths (fatalities).

## Dataset Files Used
- smokers.csv (smoking prevalence by age/sex/year)
- fatalities.csv (deaths by cause/sex/year)
- admissions.csv (hospital admissions by cause/sex/year)
- metrics.csv (tobacco prices/affordability/expenditure by year)
- prescriptions.csv (cessation prescriptions and costs by year)

## Project Workflow
1. Data preprocessing + integration (merge all sources into one dataset).
2. EDA (plots + correlation analysis).
3. Model training (Logistic Regression + Random Forest).
4. Evaluation (accuracy, precision, recall, F1, ROC-AUC).
5. Explainability (SHAP).
6. Deployment (Streamlit app).

## How to Run
### 1) Build dataset
python -m src.data.make_dataset

text

### 2) Train model
python -m src.models.train

text

### 3) Evaluate model
python -m src.models.evaluate

text

### 4) Explainability (SHAP)
python -m src.models.explain

text

### 5) Run Streamlit app
python -m streamlit run app/app.py

text

## Results (fill your values)
- Accuracy: 1.0
- Precision: 1.0
- Recall: 1.0
- F1: 1.0
- ROC-AUC: 1.0

## Monitoring & Maintenance (short)
Model should be retrained when new years of data are added; monitor performance by tracking evaluation metrics over time.