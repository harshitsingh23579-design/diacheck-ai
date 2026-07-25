import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
from PIL import Image
import base64
from io import BytesIO

@st.cache_data
def get_image_html(path, height=280):
    img = Image.open(path)

    # Resize down so the file isn't bigger than it needs to be
    max_width = 700
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(img.height * ratio)))

    # Compress as JPEG instead of raw PNG - much smaller file size
    img = img.convert("RGB")
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=70, optimize=True)
    b64 = base64.b64encode(buffer.getvalue()).decode()

    return (f'<img src="data:image/jpeg;base64,{b64}" '
            f'style="width:100%; height:{height}px; object-fit:cover; border-radius:16px;" />')

def render_fixed_image(path, height=280):
    st.markdown(get_image_html(path, height), unsafe_allow_html=True)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="DiaCheck AI", page_icon="🩺", layout="wide")

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load('diabetes_model.pkl')
    scaler = joblib.load('scaler.pkl')
    explainer = shap.TreeExplainer(model)
    return model, scaler, explainer

model, scaler, explainer = load_model_and_scaler()
feature_names = ["Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness",
                  "Insulin", "BMI", "Pedigree Function", "Age"]

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
    font-size: 18px;
}
p, li, .stMarkdown, .stCaption {
    font-size: 17px !important;
}
h4 {
    font-size: 24px !important;
}
h5 {
    font-size: 20px !important;
}

.stApp {
    background-image:
        radial-gradient(circle, rgba(0,114,181,0.06) 1px, transparent 1px),
        linear-gradient(180deg, #EAF3FB 0%, #F7F9FC 40%, #EFF6F4 100%);
    background-size: 22px 22px, 100% 100%;
    background-attachment: fixed;
}

.main {
    background: transparent;
}

/* ---- NAVBAR ---- */
.navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 4px 24px;
}
.navbar-logo {
    font-size: 32px;
    font-weight: 700;
    color: #0072B5;
    letter-spacing: -0.5px;
}
.navbar-links {
    display: flex;
    gap: 28px;
    align-items: center;
    font-size: 16px;
    color: #555;
}
.navbar-links a {
    color: #555;
    text-decoration: none;
    font-weight: 600;
    cursor: pointer;
}
.navbar-links a:hover {
    color: #0072B5;
}

/* ---- HERO ---- */
.st-key-hero_section {
    background: linear-gradient(135deg, #EAF6FF 0%, #F7FBFA 100%);
    border-radius: 20px;
    padding: 40px 36px;
    margin-bottom: -60px;
}
.hero-badge {
    background: white;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 14px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    margin-right: 10px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

/* ---- FLOATING SEARCH CARD ---- */
.st-key-quickcheck_section {
    background: white;
    border-radius: 16px;
    padding: 20px 24px;
    box-shadow: 0 10px 30px rgba(0,50,90,0.12);
    margin: 0 0 40px 0;
    position: relative;
    z-index: 10;
}
.pill-tag {
    background: #F0F4F8;
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 12px;
    color: #444;
    display: inline-block;
    margin: 4px 6px 0 0;
}
.pill-tag-active {
    background: #E6F1FB;
    color: #0072B5;
    font-weight: 600;
}

/* ---- SPECIALTY CARDS ---- */
.specialty-card {
    border-radius: 14px;
    padding: 18px 14px;
    text-align: center;
    transition: 0.2s;
    display: block;
    text-decoration: none;
    color: inherit;
    cursor: pointer;
}
.specialty-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 20px rgba(0,50,90,0.12);
}

/* ---- NATIVE BORDERED CONTAINER (used for widget cards) ---- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 14px;
    padding: 12px 16px;
    box-shadow: 0 6px 24px rgba(0,50,90,0.08);
    border: 1px solid rgba(0,114,181,0.06) !important;
}

/* ---- GENERAL CARDS ---- */
.card {
    background: white;
    padding: 32px 28px;
    border-radius: 14px;
    box-shadow: 0 6px 24px rgba(0,50,90,0.08);
    margin-bottom: 20px;
    border: 1px solid rgba(0,114,181,0.06);
}

/* ---- RESULT CARDS ---- */
.result-high {
    background: linear-gradient(135deg, #FF6B6B 0%, #FF8E8E 100%);
    color: white;
    padding: 24px;
    border-radius: 14px;
    text-align: center;
    box-shadow: 0 6px 20px rgba(255,107,107,0.3);
}
.result-low {
    background: linear-gradient(135deg, #00B894 0%, #55EFC4 100%);
    color: white;
    padding: 24px;
    border-radius: 14px;
    text-align: center;
    box-shadow: 0 6px 20px rgba(0,184,148,0.3);
}
.result-moderate {
    background: linear-gradient(135deg, #F5A623 0%, #FFD37A 100%);
    color: white;
    padding: 24px;
    border-radius: 14px;
    text-align: center;
    box-shadow: 0 6px 20px rgba(245,166,35,0.3);
}
.result-high h2, .result-low h2, .result-moderate h2 {
    margin: 0;
    font-size: 26px;
}
.result-high p, .result-low p, .result-moderate p {
    margin-top: 8px;
    opacity: 0.95;
}

/* ---- BUTTONS ---- */
.stButton>button {
    background: linear-gradient(135deg, #0072B5 0%, #00A896 100%);
    color: white;
    font-weight: 600;
    padding: 12px 0;
    border-radius: 10px;
    border: none;
    width: 100%;
    transition: 0.2s;
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0,114,181,0.35);
}

/* ---- FOOTER ---- */
.footer {
    text-align: center;
    color: #888;
    font-size: 13px;
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid #E0E0E0;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# NAVBAR
# =========================================================
st.markdown("""
<div class="navbar">
    <div class="navbar-logo">🩺 DiaCheck AI</div>
    <div class="navbar-links">
        <a href="#how-it-works">How it works</a>
        <a href="#lifestyle-screener">No lab results?</a>
        <a href="#faq">FAQ</a>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# HERO SECTION
# =========================================================
with st.container(key="hero_section"):
    hero_left, hero_right = st.columns([1.2, 1])

    with hero_left:
        st.markdown("""
        <h1 style="font-size:46px; line-height:1.25; margin-bottom:16px; color:#1A1A1A; font-weight:700;">
            Know your diabetes risk<br>before it becomes a diagnosis
        </h1>
        <p style="color:#555; font-size:19px; max-width:42ch; margin-bottom:22px;">
            An AI screening tool trained on public health data, built to help you understand your risk in minutes.
        </p>
        <div style="margin-bottom:18px;">
            <span class="hero-badge">🛡️ Trained on public health data</span>
            <span class="hero-badge">🔒 Nothing you enter is stored</span>
        </div>
        """, unsafe_allow_html=True)

        photo_loaded = False
        for ext in ["jpg", "jpeg", "png"]:
            try:
                render_fixed_image(f"assets/photo.{ext}", height=280)
                photo_loaded = True
                break
            except FileNotFoundError:
                continue
        if not photo_loaded:
            st.info("Add your photo to assets/photo.jpg (or .png)")

    with hero_right:
        try:
            render_fixed_image("assets/hero.jpg", height=280)
        except FileNotFoundError:
            st.info("Add your photo to assets/hero.jpg")



# =========================================================
# QUOTE
# =========================================================
st.markdown("""
<p style="text-align:center; font-size:20px; font-style:italic; color:#0072B5; margin:36px 0; font-weight:600;">
    "The best way to predict your future health is to understand it today."
</p>
""", unsafe_allow_html=True)

# =========================================================
# CAUSES & CARE
# =========================================================
st.markdown("#### 🔍 Causes & Care")
cause_col, cure_col = st.columns(2)

with cause_col:
    try:
        cause_img_html = get_image_html("assets/cause.jpg", height=200)
    except FileNotFoundError:
        cause_img_html = '<p style="color:#999;">Add assets/cause.jpg</p>'
    st.markdown(f"""
    <div class="card">
        {cause_img_html}
        <h5 style="margin-top:14px;">Common Causes</h5>
        <p style="color:#555; font-size:16px;">Insulin resistance, excess body weight, sedentary lifestyle, and genetics are key contributors to Type 2 diabetes.</p>
    </div>
    """, unsafe_allow_html=True)

with cure_col:
    try:
        cure_img_html = get_image_html("assets/cure.jpg", height=200)
    except FileNotFoundError:
        cure_img_html = '<p style="color:#999;">Add assets/cure.jpg</p>'
    st.markdown(f"""
    <div class="card">
        {cure_img_html}
        <h5 style="margin-top:14px;">Management & Care</h5>
        <p style="color:#555; font-size:16px;">Balanced nutrition, regular exercise, medication when prescribed, and routine screening help manage and delay onset.</p>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# FLOATING QUICK-CHECK CARD
# =========================================================
with st.container(key="quickcheck_section"):
    st.markdown("""
    <h5 style="margin-bottom:4px;">Quick Diabetes Risk Check</h5>
    <p style="color:#888; font-size:15px; margin-bottom:14px;">Enter your glucose and BMI for an instant estimate</p>
    """, unsafe_allow_html=True)

    fc1, fc2, fc3 = st.columns([1, 1, 0.3])
    with fc1:
        quick_glucose = st.number_input("Glucose level (mg/dL)", min_value=0, max_value=300, value=100, key="quick_glucose")
    with fc2:
        quick_bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, key="quick_bmi")
    with fc3:
        st.markdown("<br>", unsafe_allow_html=True)
        quick_check_clicked = st.button("🔍", key="quick_check_btn")

    st.markdown("""
    <p style="font-size:14px; color:#888; margin:14px 0 6px;">You may be checking for</p>
    <span class="pill-tag">Type 2 risk</span>
    <span class="pill-tag">Family history</span>
    <span class="pill-tag">Blood pressure</span>
    <span class="pill-tag pill-tag-active">More ↓</span>
    """, unsafe_allow_html=True)

    if quick_check_clicked:
        # Uses sensible defaults for fields not shown in this quick version
        quick_input = np.array([[1, quick_glucose, 70, 20, 80, quick_bmi, 0.5, 30]])
        quick_scaled = scaler.transform(quick_input)
        quick_prob = model.predict_proba(quick_scaled)[0][1] * 100

        if quick_prob >= 50:
            st.markdown(f"""
            <div class="result-high" style="margin-top:14px;">
                <h2 style="font-size:20px;">⚠️ Estimated risk: {quick_prob:.0f}%</h2>
                <p>Fill the full form below for a detailed, explainable result.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-low" style="margin-top:14px;">
                <h2 style="font-size:20px;">✅ Estimated risk: {quick_prob:.0f}%</h2>
                <p>Fill the full form below for a detailed, explainable result.</p>
            </div>
            """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)



# =========================================================
# POPULAR / SPECIALTY CARDS
# =========================================================
st.markdown("<h4 style='margin-bottom:16px;'>Popular on DiaCheck</h4>", unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns(4)
specialties = [
    ("🩸", "Glucose check", "#E6F1FB"),
    ("⚖️", "BMI screening", "#EAF6EE"),
    ("📋", "Full risk report", "#FFF3E0"),
    ("🧬", "Family history", "#FDEAF0"),
]
for col, (icon, label, bg) in zip([s1, s2, s3, s4], specialties):
    with col:
        st.markdown(f"""
        <a href="#full-assessment" class="specialty-card" style="background:{bg};">
            <div style="font-size:26px;">{icon}</div>
            <div style="font-size:15px; margin-top:8px; font-weight:600;">{label}</div>
        </a>
        """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# =========================================================
# STATS SECTION
# =========================================================
st.markdown("#### 📈 Why Early Detection Matters")

stat1, stat2, stat3 = st.columns(3)
with stat1:
    st.markdown("""
    <div class="card" style="text-align:center;">
        <h2 style="color:#0072B5; margin:0; font-size:38px;">537M+</h2>
        <p style="color:#555; font-size:16px;">Adults living with diabetes worldwide</p>
    </div>
    """, unsafe_allow_html=True)
with stat2:
    st.markdown("""
    <div class="card" style="text-align:center;">
        <h2 style="color:#0072B5; margin:0; font-size:38px;">50%</h2>
        <p style="color:#555; font-size:16px;">Cases go undiagnosed until complications appear</p>
    </div>
    """, unsafe_allow_html=True)
with stat3:
    st.markdown("""
    <div class="card" style="text-align:center;">
        <h2 style="color:#0072B5; margin:0; font-size:38px;">70%</h2>
        <p style="color:#555; font-size:16px;">Of Type 2 cases can be delayed with early action</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# HOW IT WORKS
# =========================================================
st.markdown('<div id="how-it-works"></div>', unsafe_allow_html=True)
st.markdown("#### ⚙️ How It Works")

step1, step2, step3 = st.columns(3)
with step1:
    st.markdown("""
    <div class="card" style="text-align:center; min-height:220px; display:flex; flex-direction:column; justify-content:center;">
        <h1 style="margin:0;">📝</h1>
        <h4>1. Enter Details</h4>
        <p style="color:#666; font-size:14px;">Fill in basic health indicators like glucose, BMI, and age.</p>
    </div>
    """, unsafe_allow_html=True)
with step2:
    st.markdown("""
    <div class="card" style="text-align:center; min-height:220px; display:flex; flex-direction:column; justify-content:center;">
        <h1 style="margin:0;">🤖</h1>
        <h4>2. AI Analyzes</h4>
        <p style="color:#666; font-size:14px;">Our model, trained on public health data, evaluates your risk.</p>
    </div>
    """, unsafe_allow_html=True)
with step3:
    st.markdown("""
    <div class="card" style="text-align:center; min-height:220px; display:flex; flex-direction:column; justify-content:center;">
        <h1 style="margin:0;">📊</h1>
        <h4>3. Get Your Result</h4>
        <p style="color:#666; font-size:14px;">See your risk score and the key factors behind it.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# MAIN PREDICTION TOOL
# =========================================================
st.markdown('<div id="full-assessment"></div>', unsafe_allow_html=True)
st.markdown("#### 🩺 Full Risk Assessment — Clinical Risk Score")
st.caption("Uses lab-based values (Glucose, Insulin, etc.) for a detailed, AI-driven risk score with explainability.")
st.markdown("""
<span class="pill-tag pill-tag-active">🧪 Clinical ML model</span>
<span class="pill-tag">Requires glucose, BMI &amp; other lab values</span>
""", unsafe_allow_html=True)

left, right = st.columns([1.1, 1])

with left:
    with st.container(border=True):
        st.markdown("##### 📋 Patient Information")

        c1, c2 = st.columns(2)
        with c1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
            blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70)
            insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=80)
            dpf = st.number_input("Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
        with c2:
            glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=100)
            skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
            bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
            age = st.number_input("Age", min_value=1, max_value=120, value=30)

        predict_clicked = st.button("🔍 Analyze Risk")

with right:
    with st.container(border=True):
        st.markdown("##### 📊 Risk Assessment")

        if predict_clicked:
            input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                                     insulin, bmi, dpf, age]])
            input_scaled = scaler.transform(input_data)

            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0][1] * 100

            # ---- GAUGE CHART ----
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability,
                number={'suffix': "%", 'font': {'size': 36}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "#0072B5", 'thickness': 0.3},
                    'bgcolor': "white",
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 30], 'color': "#D4F4DD"},
                        {'range': [30, 60], 'color': "#FFF3CD"},
                        {'range': [60, 100], 'color': "#FFD6D6"}
                    ],
                }
            ))
            fig.update_layout(height=260, margin=dict(t=10, b=10, l=20, r=20),
                               paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

            if prediction == 1:
                st.markdown(f"""
                <div class="result-high">
                    <h2>⚠️ High Risk</h2>
                    <p>Estimated probability: {probability:.1f}%. Please consult a healthcare professional.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-low">
                    <h2>✅ Low Risk</h2>
                    <p>Estimated probability: {probability:.1f}%. Keep up the healthy lifestyle!</p>
                </div>
                """, unsafe_allow_html=True)

            st.caption("This tool is for educational/screening awareness only and is not a substitute for professional medical diagnosis.")

            # ---- SHAP EXPLANATION ----
            st.markdown("##### 🧠 Why this result?")

            shap_values = explainer.shap_values(input_scaled)

            if isinstance(shap_values, list):
                raw_values = shap_values[1][0]
            else:
                shap_values = np.array(shap_values)
                if shap_values.ndim == 3:
                    raw_values = shap_values[0, :, 1]
                else:
                    raw_values = shap_values[0]

            raw_values = np.array(raw_values, dtype=float).flatten()

            contributions = list(zip(feature_names, raw_values))
            contributions.sort(key=lambda x: abs(x[1]), reverse=True)

            top_features = contributions[:5]
            feat_labels = [f[0] for f in top_features]
            feat_values = [f[1] for f in top_features]
            colors = ["#FF6B6B" if v > 0 else "#00B894" for v in feat_values]

            fig2, ax = plt.subplots(figsize=(6, 3))
            ax.barh(feat_labels, feat_values, color=colors)
            ax.set_xlabel("Impact on Risk Prediction")
            ax.axvline(0, color="#888", linewidth=0.8)
            ax.invert_yaxis()
            fig2.patch.set_alpha(0)
            ax.set_facecolor("none")
            st.pyplot(fig2)

            st.caption("🔴 Red bars increase risk · 🟢 Green bars decrease risk. Showing top 5 contributing factors for this prediction.")
        else:
            st.info("Fill in the patient details and click **Analyze Risk** to see the assessment.")

st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# LIFESTYLE RISK SCREENER (NO LAB VALUES NEEDED)
# =========================================================
st.markdown('<div id="lifestyle-screener"></div>', unsafe_allow_html=True)
st.markdown("#### 🧭 Don't Have Your Lab Results? Try This Instead")
st.markdown("""
<span class="pill-tag pill-tag-active">🧭 Rule-based screener</span>
<span class="pill-tag">No glucose, insulin, or BMI required</span>
<p style="color:#555; font-size:16px; margin-top:10px; margin-bottom:16px;">
No glucose, insulin, or blood test needed. Answer a few lifestyle questions to get a
quick risk category based on well-known diabetes risk factors. This is a simpler
screening aid, not the same clinical model used above.
</p>
""", unsafe_allow_html=True)

ls_left, ls_right = st.columns([1.1, 1])

with ls_left:
    with st.container(border=True):
        st.markdown("##### 📋 Lifestyle & Risk Factors")

        lc1, lc2 = st.columns(2)
        with lc1:
            ls_age = st.selectbox(
                "Age group",
                ["Under 45", "45–64", "65 or older"],
                key="ls_age"
            )
            ls_family = st.selectbox(
                "Family history of diabetes",
                ["No family history", "One parent or sibling", "Both parents or multiple relatives"],
                key="ls_family"
            )
            ls_activity = st.selectbox(
                "Physical activity",
                ["Active (≥30 min most days)", "Not regularly active"],
                key="ls_activity"
            )
            ls_bp = st.selectbox(
                "Blood pressure history",
                ["Normal / not sure", "History of high blood pressure"],
                key="ls_bp"
            )
        with lc2:
            ls_weight = st.selectbox(
                "How would you describe your weight?",
                ["Normal weight", "Somewhat overweight", "Significantly overweight / obese"],
                key="ls_weight"
            )
            ls_gdm = st.selectbox(
                "History of gestational diabetes or large-birth-weight baby",
                ["No / not applicable", "Yes"],
                key="ls_gdm"
            )
            ls_symptoms = st.multiselect(
                "Any of these symptoms currently?",
                ["Increased thirst", "Frequent urination", "Unexplained fatigue",
                 "Blurred vision", "Slow-healing cuts or wounds"],
                key="ls_symptoms"
            )

        lifestyle_check_clicked = st.button("🧭 Check My Lifestyle Risk", key="lifestyle_check_btn")

with ls_right:
    with st.container(border=True):
        st.markdown("##### 📊 Lifestyle Risk Result")

        if lifestyle_check_clicked:
            score = 0

            age_points = {"Under 45": 0, "45–64": 2, "65 or older": 3}
            family_points = {"No family history": 0, "One parent or sibling": 1,
                              "Both parents or multiple relatives": 2}
            activity_points = {"Active (≥30 min most days)": 0, "Not regularly active": 2}
            bp_points = {"Normal / not sure": 0, "History of high blood pressure": 2}
            weight_points = {"Normal weight": 0, "Somewhat overweight": 1,
                              "Significantly overweight / obese": 3}
            gdm_points = {"No / not applicable": 0, "Yes": 2}

            score += age_points[ls_age]
            score += family_points[ls_family]
            score += activity_points[ls_activity]
            score += bp_points[ls_bp]
            score += weight_points[ls_weight]
            score += gdm_points[ls_gdm]
            score += len(ls_symptoms)  # 1 point per symptom

            max_score = 3 + 2 + 2 + 2 + 3 + 2 + 5  # = 19

            fig3 = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                number={'font': {'size': 36}},
                gauge={
                    'axis': {'range': [0, max_score], 'tickwidth': 1},
                    'bar': {'color': "#0072B5", 'thickness': 0.3},
                    'bgcolor': "white",
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 4], 'color': "#D4F4DD"},
                        {'range': [4, 9], 'color': "#FFF3CD"},
                        {'range': [9, max_score], 'color': "#FFD6D6"}
                    ],
                }
            ))
            fig3.update_layout(height=260, margin=dict(t=10, b=10, l=20, r=20),
                                paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig3, use_container_width=True)

            if score >= 9:
                st.markdown(f"""
                <div class="result-high">
                    <h2>⚠️ Higher Risk Category</h2>
                    <p>Score: {score}/{max_score}. We recommend getting a glucose/blood test and speaking with a doctor soon.</p>
                </div>
                """, unsafe_allow_html=True)
            elif score >= 4:
                st.markdown(f"""
                <div class="result-moderate">
                    <h2>🟠 Moderate Risk Category</h2>
                    <p>Score: {score}/{max_score}. Consider a checkup and small lifestyle changes to lower your risk.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-low">
                    <h2>✅ Lower Risk Category</h2>
                    <p>Score: {score}/{max_score}. Keep up your healthy habits!</p>
                </div>
                """, unsafe_allow_html=True)

            st.caption(
                "This is a lifestyle-based screener, not a diagnostic model. It does not use "
                "glucose, BMI, or insulin values, and is meant only to guide whether to seek a proper "
                "clinical test."
            )
        else:
            st.info("Answer the questions and click **Check My Lifestyle Risk** — no lab values required.")

st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# TRUST & PRIVACY
# =========================================================
st.markdown("""
<div class="card" style="background:#EAF6F0; border-left: 5px solid #00B894;">
    <h4>🔒 Your Privacy Matters</h4>
    <p style="color:#444; font-size:15px;">
    We do not store, save, or share any information you enter. All predictions happen instantly
    in your browser session and are discarded immediately after. This tool is built for
    educational and awareness purposes only and does not replace professional medical advice.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# FAQ
# =========================================================
st.markdown('<div id="faq"></div>', unsafe_allow_html=True)
st.markdown("#### ❓ Frequently Asked Questions")

with st.expander("Is this a medical diagnosis?"):
    st.write("No. This tool estimates risk based on patterns learned from public health data. Please consult a doctor for an official diagnosis.")

with st.expander("Is my data saved or shared?"):
    st.write("No. Nothing you enter is stored. Each prediction happens instantly and is not saved anywhere.")

with st.expander("How accurate is this model?"):
    st.write("The model was trained and tested on public health datasets and achieves approximately 74-78% accuracy. It is a screening aid, not a certified diagnostic tool.")

with st.expander("Who built this?"):
    st.write("This tool was built as part of a Social Internship project focused on SDG 3: Good Health & Well-Being, using AI/ML techniques for early health risk screening.")

st.markdown("<br>", unsafe_allow_html=True)

# =========================================================
# FEEDBACK
# =========================================================
st.markdown("#### 💬 Tried the Tool? Share Your Feedback")

with st.form("feedback_form"):
    fb_name = st.text_input("Name (optional)")
    fb_rating = st.slider("How helpful was this tool?", 1, 5, 3)
    fb_comment = st.text_area("Any comments or suggestions?")
    submitted = st.form_submit_button("Submit Feedback")
    if submitted:
        st.success("Thank you for your feedback! 🙏")

# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer">
    DiaCheck AI — Built as part of a Social Internship project | Aligned with SDG 3: Good Health & Well-Being<br>
    ⚠️ For educational/screening purposes only. Not a substitute for professional medical diagnosis.
</div>
""", unsafe_allow_html=True)
