![CodeX Beverage: Price Prediction](assets/thumbnail.png)

## 🚀 Live Demo

[Try the application live](https://virtual-internship-1-project-3-codex-project-cebjqyatucxtkjowd.streamlit.app/)

## 🌐 Live Presentation

[➤ Click here to view the live presentation](https://uttamvardam.github.io/Virtual-Internship-1-Project-3-CodeX-Project/)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?logo=streamlit&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM%20(92.35%25)-2563EB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikit-learn&logoColor=white)

An interactive **Streamlit** client-demo application built for the **CodeX Beverage Pricing Intelligence** project. It uses the best-performing **LightGBM Classifier** (`92.35%` test accuracy) from the modeling phase to predict the optimal beverage price range for a given consumer profile.

---

## Table of Contents

- [Business Context](#business-context)
- [Application Highlights](#application-highlights)
- [Model Evaluation & Selection](#model-evaluation--selection)
- [Feature Engineering & Inference Pipeline](#feature-engineering--inference-pipeline)
- [Input Schema](#input-schema)
- [Project Structure](#project-structure)
- [Local Setup & Running the App](#local-setup--running-the-app)
- [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)

---

## Business Context

To support CodeX's market launch and pricing strategy, survey data from `29,956` cleaned consumer records was analyzed and modeled across four target price brackets (`₹ 50-100`, `₹ 100-150`, `₹ 150-200`, and `₹ 200-250`). This web application packages the trained model and preprocessing pipeline into a clean, client-ready interface so stakeholders can test different consumer personas interactively and inspect predicted price positioning in real time.

---

## Application Highlights

- **Clean 4-Column Input Layout:** Captures all `15` demographic, behavioral, and preference inputs in a responsive grid.
- **Unbiased Initial State:** All fields start blank with helpful placeholders rather than pre-filled defaults.
- **Input Validation:** Alerts the user with the exact list of missing fields if **Calculate Price Range** is clicked before completing the form.
- **Change Detection:** Automatically clears stale predictions and displays a prompt listing modified fields whenever inputs change after a calculation.
- **Fast Inference:** Caches the serialized model artifact (`artifacts/model.joblib`) with `@st.cache_resource` for instant predictions across interactions.
- **Data-Quality Guardrail:** Flags rare demographic combinations identified during data cleaning (such as `Occupation = Student` with `Age` in `56–70`) while still returning a prediction.

---

## Model Evaluation & Selection

Six supervised classification algorithms were trained and evaluated on a `75% / 25%` train-test split (`22,467` training rows, `7,489` test rows, `random_state=42`):

| Model | Test Accuracy | Status |
| :--- | :---: | :---: |
| **LightGBM** | **92.35%** | **Selected** |
| XGBoost | 92.27% | Evaluated |
| Random Forest | 89.50% | Evaluated |
| Support Vector Machine (SVM) | 85.62% | Evaluated |
| Logistic Regression | 81.21% | Evaluated |
| Gaussian Naive Bayes | 60.24% | Evaluated |

### Selected LightGBM Per-Class Test Performance

| Price Range (`₹`) | Encoded Label | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `100-150` | `0` | 0.91 | 0.90 | 0.91 | 1,930 |
| `150-200` | `1` | 0.90 | 0.91 | 0.90 | 2,223 |
| `200-250` | `2` | 0.96 | 0.96 | 0.96 | 2,430 |
| `50-100` | `3` | 0.93 | 0.91 | 0.92 | 906 |
| **Overall / Weighted Avg** | — | **0.92** | **0.92** | **0.92** | **7,489** |

---

## Feature Engineering & Inference Pipeline

Every user submission passes through [`predictor.py`](predictor.py) to replicate the exact training pipeline before calling `LGBMClassifier.predict()`:

1. **Age Binning (`age_group`)**  
   Maps numeric `Age` (`18–70`) into five brackets: `18-25`, `26-35`, `36-45`, `46-55`, `56-70`.
2. **Consume Frequency & Awareness Brand Score (`cf_ab_score`)**  
   - `frequency_score`: `0-2 times` → `1`, `3-4 times` → `2`, `5-7 times` → `3`  
   - `awareness_score`: `0 to 1` → `1`, `2 to 4` → `2`, `above 4` → `3`  
   - Formula: `round(frequency_score / (awareness_score + frequency_score), 2)`
3. **Zone Affluence Score (`zas_score`)**  
   - `zone_score`: `Rural` → `1`, `Semi-Urban` → `2`, `Urban` → `3`, `Metro` → `4`  
   - `income_score`: `Not Reported` → `0`, `<10L` → `1`, `10L - 15L` → `2`, `16L - 25L` → `3`, `26L - 35L` → `4`, `> 35L` → `5`  
   - Formula: `zone_score * income_score`
4. **Brand Switching Indicator (`bsi`)**  
   - `1` if `current_brand != "Established"` and `reasons_for_choosing_brands` is `"Price"` or `"Quality"`, otherwise `0`.
5. **Encoding & Schema Alignment**  
   - Applies saved `LabelEncoder`s to `age_group`, `income_levels`, `health_concerns`, `consume_frequency(weekly)`, and `preferable_consumption_size`.
   - Applies one-hot encoding (`pd.get_dummies`) to remaining categorical columns, sanitizes special characters to `_` for LightGBM compatibility, and reindexes to the exact `41` feature columns stored in `artifacts/model.joblib`.

---

## Input Schema

| UI Field | Type | Allowed Values |
| :--- | :--- | :--- |
| **Age** | Integer | `18` – `70` |
| **Gender** | Category | `M`, `F` |
| **Zone** | Category | `Metro`, `Urban`, `Semi-Urban`, `Rural` |
| **Occupation** | Category | `Entrepreneur`, `Working Professional`, `Student`, `Retired` |
| **Income Level (In L)** | Category | `<10L`, `10L - 15L`, `16L - 25L`, `26L - 35L`, `> 35L`, `Not Reported` |
| **Consume Frequency(weekly)** | Category | `0-2 times`, `3-4 times`, `5-7 times` |
| **Current Brand** | Category | `Established`, `Newcomer` |
| **Preferable Consumption Size** | Category | `Small (250 ml)`, `Medium (500 ml)`, `Large (1 L)` |
| **Awareness of other brands** | Category | `0 to 1`, `2 to 4`, `above 4` |
| **Reasons for choosing brands** | Category | `Quality`, `Price`, `Availability`, `Brand Reputation` |
| **Flavor Preference** | Category | `Traditional`, `Exotic` |
| **Purchase Channel** | Category | `Online`, `Retail Store` |
| **Packaging Preference** | Category | `Premium`, `Simple`, `Eco-Friendly` |
| **Health Concerns** | Category | `Low (Not very concerned)`, `Medium (Moderately health-conscious)`, `High (Very health-conscious)` |
| **Typical Consumption Situations** | Category | `Active (eg. Sports, gym)`, `Casual (eg. At home)`, `Social (eg. Parties)` |

---

## Project Structure

```text
.
├── app.py                  # Streamlit UI, form validation, change detection, and result card
├── predictor.py            # Feature engineering, encoding alignment, and LightGBM inference
├── requirements.txt        # Python package dependencies
├── README.md               # Project documentation
├── .gitignore              # Excludes caches, checkpoints, MLflow runs, and IDE configs
├── assets/
│   └── thumbnail.png       # Repository banner thumbnail
└── artifacts/
    └── model.joblib        # Serialized LightGBM model, encoders, and feature column list
```

---

## Local Setup & Running the App

### 1. Clone the Repository

```bash
git clone https://github.com/uttamvardam/Virtual-Internship-1-Project-3-CodeX-Project.git
cd Virtual-Internship-1-Project-3-CodeX-Project
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (by default `http://localhost:8501`).

---

## Deploying to Streamlit Community Cloud

1. Push this repository (`app.py`, `predictor.py`, `requirements.txt`, `README.md`, `.gitignore`, and `artifacts/model.joblib`) to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy**.
