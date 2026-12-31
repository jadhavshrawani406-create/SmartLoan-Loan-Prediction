import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import pypdfium2 as pdfium
from PIL import Image, ImageOps

st.set_page_config(page_title="SmartLoan", page_icon="🏦", layout="centered")

NAVY, BLUE, GREEN, RED = "#0B2E4F", "#0369A1", "#15803D", "#B91C1C"

# ---------- Style: sky blue background, white cards ----------
st.markdown(f"""
<style>
.stApp {{background: linear-gradient(180deg, #87CEEB 0%, #D6F0FB 45%, #F3FAFE 100%);}}
header[data-testid="stHeader"] {{background: transparent;}}
h1, h2, h3, p, label {{color: {NAVY} !important;}}
div[data-testid="stForm"], div[data-testid="stMetric"] {{
    background: white; border-radius: 14px; padding: 20px;
    border-top: 5px solid {BLUE};}}
.stButton button, .stFormSubmitButton button {{
    background: {BLUE}; border: none; border-radius: 8px; width: 100%;}}
.stButton button p, .stFormSubmitButton button p {{color: white !important;}}
</style>""", unsafe_allow_html=True)

# ---------- Pictures (drawn in code, no internet needed) ----------
def svg(body):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 180" width="700">'
            + body + '</svg>')

HOUSE = svg(f'''<rect y="150" width="700" height="30" fill="#86C97B"/>
<circle cx="620" cy="45" r="28" fill="#FFD54A"/>
<path d="M90 80 L170 25 L250 80Z" fill="{NAVY}"/>
<rect x="108" y="80" width="124" height="70" fill="white"/>
<rect x="153" y="105" width="34" height="45" fill="{BLUE}"/>
<path d="M350 65 L440 25 L530 65Z" fill="{BLUE}"/>
<rect x="362" y="65" width="156" height="85" fill="white"/>
<g fill="{NAVY}"><rect x="380" y="78" width="14" height="72"/>
<rect x="433" y="78" width="14" height="72"/><rect x="486" y="78" width="14" height="72"/></g>''')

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

def read_pan(file):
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
    return found

def inr(n):
    s = str(round(n))
    if len(s) <= 3:
        return "₹" + s
    head = re.sub(r"\B(?=(\d{2})+$)", ",", s[:-3])
    return f"₹{head},{s[-3:]}"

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

st.title("🏦 SmartLoan")
st.write("Check your loan eligibility in three steps.")
steps = ["1. Your details", "2. Documents", "3. Result"]
for i, (col, label) in enumerate(zip(st.columns(3), steps), start=1):
    col.markdown(f"**✅ {label}**" if i < st.session_state.page else
                 f"**🔵 {label}**" if i == st.session_state.page else f"⚪ {label}")

if st.session_state.page == 1:
    st.image(HOUSE)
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
    if st.button("Verify and see result"):
        if not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", pan):
            st.error("Invalid PAN format.")
        elif not re.fullmatch(r"[0-9]{12}", aadhaar):
            st.error("Aadhaar must be 12 digits.")
        elif id_file is None or income_file is None:
            st.error("Upload both documents.")
        else:
            with st.spinner("Reading PAN card..."):
                found = read_pan(id_file)
            if pan in found:
                go_to(3)
            st.error("Typed PAN was not found on the card. Check it or upload a clearer file.")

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