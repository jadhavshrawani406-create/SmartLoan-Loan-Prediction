# SmartLoan-Loan-Prediction

# SmartLoan: Loan Approval Prediction

A 3-step Streamlit app: applicant details, document check, result.

## Features
- Logistic Regression model
- OCR-based PAN number matching (demo only, not real verification)
- Approval score gauge and explanation chart

## Run
```bash
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py --theme.base light --theme.primaryColor "#0369A1"
```
