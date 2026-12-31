# 🏦 SmartLoan: Loan Approval Prediction System

SmartLoan is a machine learning web app that estimates whether a loan
application is likely to be approved. It is built with Python,
scikit-learn and Streamlit.

## 📌 Problem Statement
Manual loan screening takes time and the reason for a decision is often
unclear. SmartLoan gives a quick estimate and shows which details moved
the score.

## ✨ Features
- 3-step flow: applicant details, document check, result
- OCR-based matching of the typed PAN number with the uploaded card
- Aadhaar number format check
- Approval score shown on a gauge chart
- Explanation chart showing what helped or hurt the score

## 🛠️ Tech Stack
| Purpose | Tool |
|---|---|
| Language | Python |
| Data handling | pandas, NumPy |
| Machine learning | scikit-learn |
| Web app | Streamlit |
| Charts | Plotly |
| OCR | EasyOCR, pypdfium2, Pillow |

## 📊 Dataset
Loan eligibility data with 614 records and 13 columns.
Target column: `Loan_Status` (Y/N). `Loan_ID` and `Gender` are not used
as model inputs.

## ⚙️ How It Works
1. Missing values are filled (median for numbers, most frequent for text).
2. Numbers are scaled and text columns are one-hot encoded.
3. A Logistic Regression model is trained on 80% of the data.
4. The app predicts the approval probability for a new applicant.

## 📈 Model Performance
| Metric | Score |
|---|---|
| Test accuracy (80/20 split) | about 86% |
| 5-fold cross-validation accuracy | about 81% |
| Recall for rejected loans (test split) | about 58% |

## 📁 Project Structure
```
├── app.py
├── train_model.py
├── loan-train.csv
├── requirements.txt
└── README.md
```

## 🚀 How to Run
```bash
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py --theme.base light --theme.primaryColor "#0369A1"
```
Then open `http://localhost:8501`.

## ⚠️ Limitations
- Document check is a demo. It does not prove a document is genuine.
- Income proof and Aadhaar card contents are not verified.
- The model misses many applications that should be rejected.
- The result is an estimate, not a bank's decision.

## 🔮 Future Scope
- Verify income proof using OCR
- Improve detection of risky applications
- Compare more algorithms
- Add suggestions for rejected applicants