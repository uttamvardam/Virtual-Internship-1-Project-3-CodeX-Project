"""Interactive Streamlit client-demo app for CodeX Beverage Price Prediction."""

from __future__ import annotations

import html

import streamlit as st

from predictor import load_model_artifact, predict_price_range

st.set_page_config(
    page_title="CodeX Beverage: Price Prediction",
    page_icon="🥤",
    layout="wide",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 2.1rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .app-header {
        text-align: center;
        margin-bottom: 1.75rem;
    }
    .app-title {
        font-size: 2.25rem;
        font-weight: 700;
        color: #1F2937;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .app-subtitle {
        font-size: 0.95rem;
        color: #6B7280;
        margin-top: 0.35rem;
    }
    .result-card {
        background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
        border: 1px solid #BFDBFE;
        border-left: 5px solid #2563EB;
        border-radius: 12px;
        padding: 1.35rem 1.6rem;
        margin-top: 1.25rem;
        margin-bottom: 1.25rem;
    }
    .result-eyebrow {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #2563EB;
        margin-bottom: 0.35rem;
    }
    .result-main {
        display: flex;
        align-items: baseline;
        gap: 0.9rem;
        flex-wrap: wrap;
    }
    .result-price {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
    }
</style>
"""

FIELD_OPTIONS: dict[str, list[str]] = {
    "gender": ["M", "F"],
    "zone": ["Metro", "Urban", "Semi-Urban", "Rural"],
    "occupation": ["Entrepreneur", "Working Professional", "Student", "Retired"],
    "income_levels": ["<10L", "10L - 15L", "16L - 25L", "26L - 35L", "> 35L", "Not Reported"],
    "consume_frequency(weekly)": ["0-2 times", "3-4 times", "5-7 times"],
    "current_brand": ["Established", "Newcomer"],
    "preferable_consumption_size": ["Small (250 ml)", "Medium (500 ml)", "Large (1 L)"],
    "awareness_of_other_brands": ["0 to 1", "2 to 4", "above 4"],
    "reasons_for_choosing_brands": ["Quality", "Price", "Availability", "Brand Reputation"],
    "flavor_preference": ["Traditional", "Exotic"],
    "purchase_channel": ["Online", "Retail Store"],
    "packaging_preference": ["Premium", "Simple", "Eco-Friendly"],
    "health_concerns": [
        "Low (Not very concerned)",
        "Medium (Moderately health-conscious)",
        "High (Very health-conscious)",
    ],
    "typical_consumption_situations": [
        "Active (eg. Sports, gym)",
        "Casual (eg. At home)",
        "Social (eg. Parties)",
    ],
}

FIELD_LABELS: dict[str, str] = {
    "age": "Age",
    "gender": "Gender",
    "zone": "Zone",
    "occupation": "Occupation",
    "income_levels": "Income Level (In L)",
    "consume_frequency(weekly)": "Consume Frequency(weekly)",
    "current_brand": "Current Brand",
    "preferable_consumption_size": "Preferable Consumption Size",
    "awareness_of_other_brands": "Awareness of other brands",
    "reasons_for_choosing_brands": "Reasons for choosing brands",
    "flavor_preference": "Flavor Preference",
    "purchase_channel": "Purchase Channel",
    "packaging_preference": "Packaging Preference",
    "health_concerns": "Health Concerns",
    "typical_consumption_situations": "Typical Consumption Situations",
}


@st.cache_resource
def get_artifact() -> dict:
    """Load and cache the trained LightGBM artifact."""
    return load_model_artifact()


def _render_html(html: str) -> None:
    """Render raw HTML without Markdown indentation/blank-line parsing artifacts."""
    compact = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_prediction_results(result: dict) -> None:
    """Display the predicted price range positioning card."""
    predicted_range = result["predicted_range"]

    if result["is_logical_outlier"]:
        st.warning(
            "Note: A 'Student' aged 56–70 was flagged as a rare demographic combination "
            "during data cleaning. Prediction is still computed below."
        )

    _render_html(
        f"""
        <div class="result-card">
            <div class="result-eyebrow">Recommended Price Positioning</div>
            <div class="result-main">
                <span class="result-price">₹ {html.escape(predicted_range)}</span>
            </div>
        </div>
        """
    )


def _select(field: str) -> str | None:
    """Render a selectbox with no preselected default value."""
    return st.selectbox(
        FIELD_LABELS[field],
        options=FIELD_OPTIONS[field],
        index=None,
        placeholder="Select an option",
        key=f"input_{field}",
    )


def main() -> None:
    """Render the CodeX Beverage Price Prediction interactive application."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    artifact = get_artifact()

    _render_html(
        """
        <div class="app-header">
            <h1 class="app-title">CodeX Beverage: Price Prediction</h1>
            <div class="app-subtitle">
                Consumer Pricing Intelligence • Powered by LightGBM (92.35% Test Accuracy)
            </div>
        </div>
        """
    )

    # Row 1
    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4, gap="medium")
    with r1_c1:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=70,
            value=None,
            step=1,
            placeholder="Enter age (18-70)",
            key="input_age",
        )
    with r1_c2:
        gender = _select("gender")
    with r1_c3:
        zone = _select("zone")
    with r1_c4:
        occupation = _select("occupation")

    # Row 2
    r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4, gap="medium")
    with r2_c1:
        income_levels = _select("income_levels")
    with r2_c2:
        consume_frequency = _select("consume_frequency(weekly)")
    with r2_c3:
        current_brand = _select("current_brand")
    with r2_c4:
        preferable_size = _select("preferable_consumption_size")

    # Row 3
    r3_c1, r3_c2, r3_c3, r3_c4 = st.columns(4, gap="medium")
    with r3_c1:
        awareness = _select("awareness_of_other_brands")
    with r3_c2:
        reasons = _select("reasons_for_choosing_brands")
    with r3_c3:
        flavor = _select("flavor_preference")
    with r3_c4:
        purchase_channel = _select("purchase_channel")

    # Row 4
    r4_c1, r4_c2, r4_c3, _ = st.columns(4, gap="medium")
    with r4_c1:
        packaging = _select("packaging_preference")
    with r4_c2:
        health_concerns = _select("health_concerns")
    with r4_c3:
        situations = _select("typical_consumption_situations")

    # Action button aligned beneath Row 4 Col 1 as in reference demo
    btn_c1, _, _, _ = st.columns(4, gap="medium")
    with btn_c1:
        calculate_clicked = st.button("Calculate Price Range", type="primary")

    user_inputs = {
        "age": age,
        "gender": gender,
        "zone": zone,
        "occupation": occupation,
        "income_levels": income_levels,
        "consume_frequency(weekly)": consume_frequency,
        "current_brand": current_brand,
        "preferable_consumption_size": preferable_size,
        "awareness_of_other_brands": awareness,
        "reasons_for_choosing_brands": reasons,
        "flavor_preference": flavor,
        "purchase_channel": purchase_channel,
        "packaging_preference": packaging,
        "health_concerns": health_concerns,
        "typical_consumption_situations": situations,
    }

    missing_fields = [
        FIELD_LABELS[field]
        for field, value in user_inputs.items()
        if value is None
    ]

    if calculate_clicked:
        if missing_fields:
            st.session_state.pop("last_prediction", None)
            st.warning(f"Please fill in all fields first: {', '.join(missing_fields)}")
        else:
            with st.spinner("Analyzing input combination..."):
                st.session_state["last_inputs"] = dict(user_inputs)
                st.session_state["last_prediction"] = predict_price_range(user_inputs, artifact)
    elif "last_inputs" in st.session_state:
        changed_fields = [
            FIELD_LABELS[field]
            for field, value in user_inputs.items()
            if value != st.session_state["last_inputs"].get(field)
        ]
        if changed_fields:
            st.session_state.pop("last_prediction", None)
            st.info(
                f"Changes made ({', '.join(changed_fields)}) — click **Calculate Price Range** "
                "to see the updated price range."
            )
    elif any(value is not None for value in user_inputs.values()):
        changed_fields = [
            FIELD_LABELS[field]
            for field, value in user_inputs.items()
            if value is not None
        ]
        st.info(
            f"Changes made ({', '.join(changed_fields)}) — fill remaining fields and click "
            "**Calculate Price Range**."
            if missing_fields
            else "All fields filled — click **Calculate Price Range** to see the predicted price range."
        )

    if "last_prediction" in st.session_state:
        render_prediction_results(st.session_state["last_prediction"])


if __name__ == "__main__":
    main()
    