# 🩺 DiaCheck AI

**An AI/ML-powered early diabetes risk screening platform**, built as part of a Social Internship project (B.Tech, AI & ML) and aligned with **UN SDG 3: Good Health & Well-Being**.

🔗 **Live App:** [diacheck-ai-for-diabetes.streamlit.app](https://diacheck-ai-for-diabetes.streamlit.app/)

---

## 📌 Overview

Diabetes is one of the fastest-growing chronic health conditions worldwide, with a large share of cases going undiagnosed until complications appear. **DiaCheck AI** offers two accessible ways to screen for risk:

- 🔬 **Clinical Risk Score** — a machine learning model (Random Forest) trained on public health data, using clinical indicators like Glucose, BMI, and Insulin, with **SHAP-based explainability** so users understand *why* they got a given risk score.
- 📋 **Lifestyle Risk Screener** — a rule-based screener (inspired by tools like FINDRISC) for users who don't have lab results. It uses only self-reportable information: age, weight, height, activity level, diet, and family history.

The goal is to make early diabetes awareness genuinely accessible — not just accurate, but usable by people without access to regular clinical checkups.

---

## ✨ Features

- ✅ AI-powered clinical risk prediction with confidence gauge
- ✅ SHAP explainability — shows top contributing factors per prediction
- ✅ Rule-based Lifestyle Risk Screener requiring no lab values
- ✅ Educational "Causes & Care" section
- ✅ FAQ and feedback collection form
- ✅ Clean, mobile-friendly, professional UI
- ✅ Fully deployed and publicly accessible

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Language | Python |
| ML / Data | scikit-learn, NumPy, joblib |
| Explainability | SHAP |
| Visualization | Plotly, Matplotlib |
| Web App / UI | Streamlit |
| Image Handling | Pillow |
| Deployment | Streamlit Community Cloud + GitHub |
| Uptime Automation | GitHub Actions + Selenium (keeps app awake) |

---

## 📂 Project Structure

```
diacheck-ai/
├── app.py                     # Main Streamlit application
├── diabetes_model.pkl         # Trained Random Forest model
├── scaler.pkl                 # Fitted StandardScaler
├── requirements.txt           # Python dependencies
├── keep_alive.py              # Script to keep the app awake
├── .streamlit/
│   └── config.toml            # Custom theme configuration
├── .github/
│   └── workflows/
│       └── keep_alive.yml     # Scheduled GitHub Action
└── assets/
    ├── hero.jpg
    ├── photo.jpg
    ├── cause.jpg
    └── cure.jpg
```

---

## 🚀 Running Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/harshitsingh23579-design/diacheck-ai.git
   cd diacheck-ai
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app**
   ```bash
   streamlit run app.py
   ```

4. Open the local URL shown in the terminal (usually `http://localhost:8501`).

---

## 🧠 Model Details

- **Dataset:** Pima Indians Diabetes Dataset
- **Algorithm:** Random Forest Classifier (class-weighted for imbalance)
- **Accuracy:** ~74% on held-out test data
- **Explainability:** SHAP (SHapley Additive exPlanations)

> ⚠️ This tool is for educational and awareness purposes only. It is not a certified medical diagnostic tool. Please consult a healthcare professional for an official diagnosis.

---

## 🌍 SDG Alignment

This project is mapped to **SDG 3: Good Health & Well-Being**, specifically supporting early detection and awareness of non-communicable diseases like Type 2 diabetes.

---

## 🔮 Future Scope

- Expand training data for broader demographic generalization
- Add multi-language support for wider accessibility
- Track risk scores over time with user accounts
- Collect and analyze real-world feedback at scale

---

## 👤 Author

**Harshit Singh**
B.Tech, CSE-AIML
KIET Group of Institutions

---

## 📄 License

This project was built for educational purposes as part of a Social Internship submission.
