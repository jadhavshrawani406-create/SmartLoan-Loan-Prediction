# 1. Import libraries
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 2. Load data
df = pd.read_csv(r"C:\Users\Shrawani Arun Jadhav\OneDrive\Desktop\data set\Projects\Smart Loan Prediction Model\train.csv")

# 3. Select columns
num_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Loan_Amount_Term", "Credit_History"]
cat_cols = ["Married", "Dependents", "Education",
            "Self_Employed", "Property_Area"]

X = df[num_cols + cat_cols]
y = df["Loan_Status"].map({"Y": 1, "N": 0})

# 4. Preprocessing
numeric = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])
categorical = Pipeline([
    ("fill", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore"))
])
prep = ColumnTransformer([
    ("num", numeric, num_cols),
    ("cat", categorical, cat_cols)
])

# 5. Build the model
model = Pipeline([
    ("prep", prep),
    ("clf", LogisticRegression(max_iter=1000))
])

# 6. Split, train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# 7. Save the model
joblib.dump(model, "loan_model.pkl")
print("Model saved")