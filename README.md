# Telco Customer Churn Prediction

![Dashboard](screenshot.png)

An end-to-end machine learning project that predicts whether a telecom customer will leave (churn). The model is served through a FastAPI backend and a Streamlit web page.

## Results

I compared 3 models with 5-fold cross-validation on the training data:

| Model | Recall | ROC-AUC | F1 |
|---|---|---|---|
| Logistic Regression | 0.799 | 0.845 | 0.634 |
| Random Forest | 0.573 | 0.823 | 0.582 |
| HistGradientBoosting | 0.609 | 0.834 | 0.610 |

Logistic Regression was selected because it had the best ROC-AUC. On a hidden test set of 1,409 customers:

- Recall: 0.79 (catches about 8 in 10 customers who leave)
- Precision: 0.50
- Full numbers are saved in `models/metrics.json`

I prioritized recall: losing a customer costs more than sending a retention offer to one who would have stayed.

## How it works

1. **Data:** Telco Customer Churn dataset from Kaggle (7,043 customers)
2. **Cleaning:** dropped `customerID`, converted `TotalCharges` to numbers, filled blanks with the median
3. **Split first:** 80/20, stratified, so the test set stays unseen
4. **Pipeline:** filling blanks, scaling, one-hot encoding, SMOTE (class balancing) and the model all sit in one pipeline, so no test data leaks into training
5. **API:** FastAPI `/predict` endpoint returns the churn probability
6. **UI:** a Streamlit page sends customer details to the API

```
User -> Streamlit page -> FastAPI -> saved model -> prediction
```

## Run it

```bash
git clone https://github.com/Aaryan151/Telco-churn.git
cd Telco-churn
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Start the API (terminal 1):

```bash
uvicorn api.main:app --reload
```

Start the page (terminal 2):

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501. API docs are at http://127.0.0.1:8000/docs.

To retrain, download the dataset from Kaggle (`blastchar/telco-customer-churn`), put the CSV in `data/`, and run:

```bash
python src/train.py
```

## Tech stack

Python, pandas, scikit-learn, imbalanced-learn (SMOTE), FastAPI, Pydantic, Streamlit

## Limitations and future work

- Not deployed to the cloud yet
- Add SHAP explanations for each prediction
- Tune the decision threshold and the models further
- Add Docker packaging