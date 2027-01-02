import os
import re
from datetime import datetime
import joblib
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import pypdfium2 as pdfium
from PIL import Image, ImageOps

st.set_page_config(page_title="SmartLoan", page_icon="🏦", layout="centered")

NAVY, BLUE, GREEN, RED = "#2E1A5E", "#5B3FB8", "#15803D", "#B91C1C"

# ---------- Style: sky blue background, white cards ----------
st.markdown(f"""
<style>
.stApp {{background: #F6F3FD;}}
header[data-testid="stHeader"] {{background: transparent;}}
h1, h2, h3, p, label {{color: {NAVY} !important;}}
div[data-testid="stForm"], div[data-testid="stMetric"] {{
    background: white; border-radius: 14px; padding: 20px;
    border-top: 5px solid {BLUE};}}
.stButton button, .stFormSubmitButton button {{
    background: {BLUE}; border: none; border-radius: 8px; width: 100%;}}
.stButton button p, .stFormSubmitButton button p {{color: white !important;}}
.block-container {{max-width: 1000px;}}
.hero {{background: linear-gradient(135deg, #2E1A5E, #7B5CD6); border-radius: 22px;
  padding: 36px; display: flex; flex-wrap: wrap; gap: 24px; align-items: center;}}
.hero * {{color: white !important;}}
.hero h1 {{font-size: 2.4rem; line-height: 1.2;}}
.card {{background: white; border-radius: 16px; padding: 18px; min-height: 135px;
  box-shadow: 0 4px 16px rgba(46,26,94,0.10); margin-bottom: 8px;}}
.mock {{background: rgba(255,255,255,0.15); border-radius: 18px; padding: 20px;
  min-width: 230px; margin-left: auto;}}
.stButton button, .stFormSubmitButton button {{border-radius: 30px !important;}}
</style>""", unsafe_allow_html=True)

# ---------- Pictures (drawn in code, no internet needed) ----------
def svg(body):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 180" width="700">'
            + body + '</svg>')

DOCS = svg(f'''<rect x="230" y="20" width="130" height="150" rx="10" fill="white"/>
<g stroke="{BLUE}" stroke-width="8"><path d="M250 55h90M250 80h90M250 105h60"/></g>
<path d="M430 30 L490 52 V100 Q485 145 430 165 Q375 145 370 100 V52Z" fill="{NAVY}"/>
<path d="M402 98 l20 20 l38 -42" stroke="white" stroke-width="12" fill="none"/>''')

@st.cache_resource
def load_model():
    return joblib.load("loan_model.pkl")

@st.cache_resource
def load_reader():
    import easyocr
    return easyocr.Reader(["en"], gpu=False)

# ---------- OCR ----------
def file_to_image(file):
    if file.name.lower().endswith(".pdf"):
        pdf = pdfium.PdfDocument(file.getvalue())
        return pdf[0].render(scale=2).to_pil().convert("RGB")
    return ImageOps.exif_transpose(Image.open(file)).convert("RGB")

def read_card(file):
    lines = load_reader().readtext(np.array(file_to_image(file)), detail=0)
    to_letter = str.maketrans("01582", "OISBZ")
    to_digit = str.maketrans("OISBZ", "01582")
    found = set()
    for line in lines:
        text = re.sub(r"[^A-Z0-9]", "", line.upper())
        for i in range(len(text) - 9):
            p = text[i:i + 10]
            fixed = (p[:5].translate(to_letter) + p[5:9].translate(to_digit)
                     + p[9].translate(to_letter))
            if re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", fixed):
                found.add(fixed)
    return found, lines

def name_score(name, lines):
    typed = re.findall(r"[A-Z]+", name.upper())
    best = 0.0
    for line in lines:
        words = re.findall(r"[A-Z]+", line.upper())
        if typed and words:
            # every typed word must match a word on the same line
            score = min(max(SequenceMatcher(None, t, w).ratio() for w in words)
                        for t in typed)
            best = max(best, score)
    return best

# ---------- Charts ----------
def style(fig, height):
    fig.update_layout(height=height, paper_bgcolor="white", plot_bgcolor="white",
                      font_color=NAVY, margin=dict(l=20, r=30, t=50, b=20))
    st.plotly_chart(fig, theme=None)

def score_chart(score):
    style(go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "%"},
        title={"text": "Approval score"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY},
               "steps": [{"range": [0, 50], "color": "#FECACA"},
                         {"range": [50, 75], "color": "#FDE68A"},
                         {"range": [75, 100], "color": "#BBF7D0"}]})), 300)

def reason_chart(model, row):
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    values = prep.transform(row)
    values = values.toarray() if hasattr(values, "toarray") else values
    effect = {}
    for feature, value in zip(prep.get_feature_names_out(), values[0] * clf.coef_[0]):
        key = feature.split("__")[1]
        if feature.startswith("cat__"):
            key = key.rsplit("_", 1)[0]
        effect[key] = effect.get(key, 0) + value
    s = pd.Series(effect).sort_values(key=abs).tail(6)
    fig = go.Figure(go.Bar(x=s.values, y=[n.replace("_", " ") for n in s.index],
                           orientation="h",
                           marker_color=[GREEN if v > 0 else RED for v in s]))
    fig.update_layout(title="What moved your score (green helps, red hurts)")
    style(fig, 340)

# ---------- Pages ----------
model = load_model()
st.session_state.setdefault("page", 1)

def go_to(page):
    st.session_state.page = page
    st.rerun()

def inr(n):
    t = str(round(n))
    if len(t) <= 3:
        return "₹" + t
    head = re.sub(r"\B(?=(\d{2})+$)", ",", t[:-3])
    return f"₹{head},{t[-3:]}"

HISTORY = "history.csv"

def save_history():
    data = st.session_state.data
    score = round(float(model.predict_proba(pd.DataFrame([data]))[0][1]) * 100)
    entry = pd.DataFrame([{
        "Date": datetime.now().strftime("%d-%m-%Y %H:%M"),
        "Name": st.session_state.name,
        "Loan amount": inr(data["LoanAmount"] * 1000),
        "Score": f"{score}%",
        "Result": "Approved" if score >= 50 else "Rejected"}])
    entry.to_csv(HISTORY, mode="a", header=not os.path.exists(HISTORY), index=False)

menu = st.radio("Menu", ["Apply for loan", "EMI calculator", "Recent history"],
                horizontal=True, label_visibility="collapsed")

if menu == "Apply for loan" and st.session_state.page == 1:
    st.markdown("""<div class="hero"><div style="flex:1; min-width:260px;">
<h1>Smart loan checks<br>made simple</h1>
<p>Enter your details, verify documents and see your estimate with reasons.</p></div>
<div class="mock"><p>Sample result</p><h2>Approval score 72%</h2>
<p>✅ Repayment history<br>✅ Income<br>⚠️ Loan amount</p></div></div>""",
                unsafe_allow_html=True)
    st.subheader("What SmartLoan does")
    cards = [("📝 Quick application", "One short form for your loan details."),
             ("🔍 PAN matching", "Demo OCR check of the typed PAN number."),
             ("📊 Clear reasons", "See what raised or lowered your score.")]
    for col, (head, text) in zip(st.columns(3), cards):
        col.markdown(f'<div class="card"><b>{head}</b><p>{text}</p></div>',
                     unsafe_allow_html=True)

if menu == "Recent history":
    st.subheader("Recent history")
    if os.path.exists(HISTORY):
        history = pd.read_csv(HISTORY)
        st.dataframe(history.tail(10).iloc[::-1], hide_index=True)
        if st.button("Clear history"):
            os.remove(HISTORY)
            st.rerun()
    else:
        st.info("No applications yet.")
    st.stop()

if menu == "EMI calculator":
    st.subheader("EMI calculator")
    principal = st.number_input("Loan amount", min_value=10000, value=500000, step=10000)
    rate = st.slider("Interest rate (% per year)", 1.0, 20.0, 9.0, 0.1)
    months = st.slider("Loan term (months)", 6, 360, 60, 6)
    r = rate / 1200
    emi = principal * r * (1 + r) ** months / ((1 + r) ** months - 1)
    total = emi * months
    a, b, c = st.columns(3)
    a.metric("Monthly EMI", inr(emi))
    b.metric("Total interest", inr(total - principal))
    c.metric("Total payment", inr(total))
    style(go.Figure(go.Pie(labels=["Principal", "Interest"],
                           values=[principal, total - principal], hole=0.6,
                           marker_colors=[BLUE, "#F59E0B"])), 320)
    st.stop()

steps = ["1. Your details", "2. Documents", "3. Result"]
for i, (col, label) in enumerate(zip(st.columns(3), steps), start=1):
    col.markdown(f"**✅ {label}**" if i < st.session_state.page else
                 f"**🔵 {label}**" if i == st.session_state.page else f"⚪ {label}")

if st.session_state.page == 1:
    with st.form("details"):
        st.subheader("Applicant details")
        a, b = st.columns(2)
        name = a.text_input("Full name")
        married = b.selectbox("Married", ["Yes", "No"])
        dependents = a.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = b.selectbox("Education", ["Graduate", "Not Graduate"])
        employed = a.selectbox("Self employed", ["No", "Yes"])
        area = b.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
        income = a.number_input("Monthly income", min_value=0, step=1000)
        co_income = b.number_input("Co-applicant income", min_value=0, step=1000)
        amount = a.number_input("Loan amount", min_value=0, step=10000)
        term = b.selectbox("Loan term (months)", [360, 180, 120, 84, 60, 36, 12])
        credit = st.radio("Past loans repaid on time?", ["Yes", "No"], horizontal=True)
        submitted = st.form_submit_button("Continue to documents")
    if submitted:
        if not name.strip() or income <= 0 or amount <= 0:
            st.error("Enter your name, income and loan amount.")
        else:
            st.session_state.name = name
            st.session_state.data = {
                "ApplicantIncome": income, "CoapplicantIncome": co_income,
                "LoanAmount": amount / 1000, "Loan_Amount_Term": term,
                "Credit_History": 1.0 if credit == "Yes" else 0.0,
                "Married": married, "Dependents": dependents,
                "Education": education, "Self_Employed": employed,
                "Property_Area": area}
            go_to(2)

elif st.session_state.page == 2:
    st.image(DOCS)
    st.subheader("Document verification")
    st.info("Demo only: use sample documents and dummy numbers.")
    pan = st.text_input("PAN number").strip().upper()
    aadhaar = st.text_input("Aadhaar number", type="password").replace(" ", "")
    types = ["pdf", "jpg", "jpeg", "png"]
    id_file = st.file_uploader("Upload PAN card", type=types)
    income_file = st.file_uploader("Upload income proof (salary slip)", type=types)
    current = (pan, aadhaar, getattr(id_file, "file_id", None),
               getattr(income_file, "file_id", None))
    if st.button("Verify documents"):
        st.session_state.pop("report", None)
        if not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", pan):
            st.error("Invalid PAN format.")
        elif not re.fullmatch(r"[0-9]{12}", aadhaar):
            st.error("Aadhaar must be 12 digits.")
        elif id_file is None or income_file is None:
            st.error("Upload both documents.")
        else:
            with st.spinner("Reading PAN card..."):
                found, lines = read_card(id_file)
            score = name_score(st.session_state.name, lines)
            name_mark = "✅" if score >= 0.85 else "⚠️" if score >= 0.7 else "❌"
            st.session_state.report = {
                "inputs": current,
                "passed": pan in found and score >= 0.7,
                "rows": [
                    ("PAN on card", "✅" if pan in found else "❌", "Typed PAN compared with card"),
                    ("Name on card", name_mark, f"Best match {score:.0%}"),
                    ("Aadhaar format", "✅", "12 digits only, not verified"),
                    ("Income proof", "⚠️", "Uploaded, contents not checked")]}

    report = st.session_state.get("report")
    if report and report["inputs"] == current:
        st.subheader("Verification report")
        st.table(pd.DataFrame(report["rows"], columns=["Check", "Status", "Detail"]))
        if not report["passed"]:
            st.error("Verification failed. Check your details or upload a clearer card.")
        elif st.button("See loan result"):
            save_history()
            go_to(3)

else:
    data = st.session_state.data
    row = pd.DataFrame([data])
    score = round(float(model.predict_proba(row)[0][1]) * 100)
    st.subheader(f"Result for {st.session_state.name}")
    if score >= 50:
        st.success("✅ Loan likely to be approved")
    else:
        st.error("❌ Loan likely to be rejected")
    a, b, c = st.columns(3)
    a.metric("Score", f"{score}%")
    b.metric("Loan amount", inr(data["LoanAmount"] * 1000))
    c.metric("Term", f"{data['Loan_Amount_Term']} mo")
    score_chart(score)
    reason_chart(model, row)
    st.caption("This is a model estimate, not a bank's decision.")
    if st.button("Start a new application"):
        st.session_state.clear()
        st.rerun()