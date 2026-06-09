## Application
import os
import sys

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import pandas as pd
import streamlit as st
from src.prediction_pipeline import (
    run_pipeline
)

from src.llm_advisor import (
    generate_llm_advice
)

# st.write(os.getcwd())

st.set_page_config(
    page_title="Intelligent Maintenance Platform",
    layout="wide"
)
st.markdown("""
<style>

/* KPI Labels */
[data-testid="stMetricLabel"] {
    font-size: 18px !important;
    font-weight: 700 !important;
}

/* KPI Values */
[data-testid="stMetricValue"] {
    font-size: 42px !important;
    font-weight: 700 !important;
}

</style>
""", unsafe_allow_html=True)

# Risk Badge Function
def risk_badge(risk):

    badges = {
        "High": "🔴 High",
        "Medium": "🟠 Medium",
        "Low": "🟢 Low"
    }

    return badges.get(risk, risk)

# Priority Badge Function
def priority_badge(priority):

    badges = {
        "Critical": "🔴 Critical",
        "High": "🟠 High",
        "Medium": "🟡 Medium",
        "Low": "🟢 Low"
    }

    return badges.get(priority, priority)

# Load the file and run pipeline
uploaded_file = st.sidebar.file_uploader(
    "Upload NASA Test Dataset",
    type=["txt"]
)

if uploaded_file is not None:

    temp_path = "temp_uploaded_file.txt"

    with open(temp_path, "wb") as f:
        f.write(
            uploaded_file.getbuffer()
        )

    df = run_pipeline(
        temp_path
    )

else:

    df = pd.read_csv(
        "outputs/dashboard_dataset.csv"
    )

if "asset_id" not in df.columns:

    df["asset_id"] = (
        "AST-" +
        df["engine_id"]
        .astype(str)
        .str.zfill(3)
    )

df["predicted_rul"] = (
    df["predicted_rul"]
    .round(0)
    .astype(int)
)

priority_rank = {
    "Critical": 4,
    "High": 3,
    "Medium": 2,
    "Low": 1
}

df["priority_rank"] = (
    df["priority"]
    .map(priority_rank)
)

#############################

st.title(
    "Intelligent Maintenance Platform"
)

st.subheader(
    "Predictive Maintenance 4.0 Dashboard"
)


# KPI Cards
st.divider()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Fleet Size",
        len(df)
    )

with col2:
    st.metric(
        "High-Risk Assets",
        len(df[df["risk"] == "High"])
    )

with col3:
    st.metric(
        "Business Critical Assets",
        len(df[df["criticality"] == "High"])
    )

with col4:
    st.metric(
        "Immediate Actions Required",
        len(df[df["priority"] == "Critical"])
    )

# Top Priority Assets Table

st.divider()

st.markdown(
    """
    <h2>
    Top Priority Assets
    </h2>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Assets requiring the most immediate maintenance attention"
)

top_assets = (
    df.sort_values(
        by=[
            "priority_rank",
            "predicted_rul"
        ],
        ascending=[
            False,
            True
        ]
    )
    .head(10)
)

priority_view = top_assets[
    [
        "asset_id",
        "predicted_rul",
        "risk",
        "priority"
    ]
].copy()

priority_view["risk"] = (
    priority_view["risk"]
    .apply(risk_badge)
)

priority_view.columns = [
    "Asset ID",
    "Predicted Remaining Useful Life - RUL (Cycles)",
    "Risk Level",
    "Maintenance Priority"
]

priority_view["Predicted Remaining Useful Life - RUL (Cycles)"] = (
    priority_view["Predicted Remaining Useful Life - RUL (Cycles)"]
    .astype(str)
)


st.table(priority_view, hide_index=True)



st.divider()

# Asset Explorer
selected_asset = st.selectbox(
    "Select Asset",
    df["asset_id"]
)

# Lookup
asset = df[
    df["asset_id"] == selected_asset
].iloc[0]


# Health Overview Details
st.divider()

st.markdown(
    """
    <h2>
    Asset Health Overview
    </h2>
    """,
    unsafe_allow_html=True
)


col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Predicted RUL",
        f"{asset['predicted_rul']} Cycles"
    )

with col2:
    st.metric(
        "Asset Age",
        f"{asset['asset_age']} Cycles"
    )

with col3:

    priority_colors = {
        "Low": "green",
        "Medium": "orange",
        "High": "red",
        "Critical": "darkred"
    }

    st.markdown(
        f"""
        <div style="font-size:16px;">
        Maintenance Priority
        </div>

        <div style="
            font-size:48px;
            font-weight:bold;
            color:{priority_colors[asset['priority']]};
        ">
        {asset['priority']}
        </div>
        """,
        unsafe_allow_html=True
    )

################################
col1, col2 = st.columns(2)

with col1:

    st.info(
        f"""
Asset ID: {asset['asset_id']}

Risk Level: {asset['risk']}

Criticality: {asset['criticality']}
"""
    )

with col2:

    st.success(
        f"""
Predicted Remaining Useful Life (RUL)

{asset['predicted_rul']} Cycles
"""
    )
#########################

st.divider()

# Health Score
health_score = int(
    asset["predicted_rul"]
    / df["predicted_rul"].max()
    * 100
)

# Display
st.markdown(
    """
    <h2>
    Health Score
    </h2>
    """,
    unsafe_allow_html=True
)

st.progress(
    health_score / 100
)

st.markdown(
    f"""
    <div style="
        font-size:24px;
        font-weight:bold;
    ">
        {health_score}/100
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# Recommendation Color
if asset["priority"] == "Critical":

    st.error(
        asset["recommendation"]
    )

elif asset["priority"] == "High":

    st.warning(
        asset["recommendation"]
    )

elif asset["priority"] == "Medium":

    st.info(
        asset["recommendation"]
    )

else:

    st.success(
        asset["recommendation"]
    )


##################################

st.divider()

st.markdown(
    """
    <h2>
    AI Maintenance Advisor
    </h2>
    """,
    unsafe_allow_html=True
)

## Generate and Display Narative using LLM
with st.spinner("Generating AI maintenance advice..."):

    advisor_text = generate_llm_advice(
        asset
    )

st.markdown(advisor_text)


