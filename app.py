import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ───────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:opsz,wght@9..40,300;9..40,400;9..40,500;9..40,600&display=swap');

    /* ── Base ─────────────────────────────────────────────── */
    html, body, .stApp {
        background-color: #F7F6F3 !important;
        font-family: 'DM Sans', sans-serif;
        color: #1C1C1E;
    }

    /* ── Hide sidebar collapse button tooltip (keyboard_double_arrow fix) ── */
    button[data-testid="collapsedControl"] {
        display: none !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1rem;
    }
    /* Hide the collapse/expand sidebar arrow button entirely */
    [data-testid="stSidebarCollapseButton"] {
        display: none !important;
    }
    /* Remove any title attribute rendered as visible text on sidebar toggle */
    button[title="keyboard_double_arrow_left"],
    button[title="keyboard_double_arrow_right"] {
        visibility: hidden !important;
    }

    /* ── Sidebar ──────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E5E3DE !important;
    }
    section[data-testid="stSidebar"] * {
        font-family: 'DM Sans', sans-serif !important;
        color: #1C1C1E !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        font-size: 14px !important;
        font-weight: 400 !important;
        padding: 6px 0 !important;
    }
    section[data-testid="stSidebar"] .stInfo {
        background: #F7F6F3 !important;
        border: 1px solid #E5E3DE !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] .stSuccess {
        background: #EEF7EE !important;
        border: 1px solid #C3E0C3 !important;
        border-radius: 8px !important;
    }

    /* ── Typography ───────────────────────────────────────── */
    h1 {
        font-family: 'DM Serif Display', Georgia, serif !important;
        font-weight: 400 !important;
        color: #1C1C1E !important;
        font-size: 2.1rem !important;
        letter-spacing: -0.01em;
        line-height: 1.2;
    }
    h2, h3 {
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 600 !important;
        color: #1C1C1E !important;
        letter-spacing: -0.01em;
    }
    h2 { font-size: 1.05rem !important; }
    h3 { font-size: 0.95rem !important; color: #444 !important; }

    /* ── Metric Cards ─────────────────────────────────────── */
    div[data-testid="metric-container"] {
        background: #FFFFFF !important;
        border: 1px solid #E5E3DE !important;
        border-radius: 10px !important;
        padding: 18px 20px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04) !important;
    }
    div[data-testid="metric-container"] label {
        color: #888 !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 11px !important;
        font-weight: 500 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #1C1C1E !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 26px !important;
        letter-spacing: -0.02em;
    }

    /* ── Buttons ──────────────────────────────────────────── */
    .stButton > button {
        background-color: #1C1C1E !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        letter-spacing: 0.01em !important;
        padding: 12px 24px !important;
        transition: background 0.2s ease, box-shadow 0.2s ease !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.15) !important;
    }
    .stButton > button:hover {
        background-color: #333 !important;
        box-shadow: 0 3px 8px rgba(0,0,0,0.18) !important;
    }

    /* ── Number Inputs ────────────────────────────────────── */
    .stNumberInput > div {
        background: transparent !important;
    }
    .stNumberInput input {
        background: #FFFFFF !important;
        border: 1px solid #D8D6D1 !important;
        border-radius: 8px !important;
        color: #1C1C1E !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 15px !important;
        font-weight: 500 !important;
        padding: 9px 12px !important;
        transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
    }
    .stNumberInput input:focus {
        border-color: #1C1C1E !important;
        box-shadow: 0 0 0 3px rgba(28,28,30,0.07) !important;
        outline: none !important;
    }
    .stNumberInput button {
        background: #F0EEE9 !important;
        border: 1px solid #D8D6D1 !important;
        color: #1C1C1E !important;
        border-radius: 6px !important;
        transition: background 0.15s ease !important;
    }
    .stNumberInput button:hover {
        background: #E5E3DE !important;
    }

    /* ── Select Boxes ─────────────────────────────────────── */
    .stSelectbox > div > div {
        background: #FFFFFF !important;
        border: 1px solid #D8D6D1 !important;
        color: #1C1C1E !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
    }

    /* ── Sliders (Data Explorer) ──────────────────────────── */
    .stSlider [data-baseweb="slider"] [role="slider"] {
        background: #1C1C1E !important;
        border: 2px solid #fff !important;
        box-shadow: 0 1px 4px rgba(0,0,0,0.2) !important;
    }

    /* ── DataFrames ───────────────────────────────────────── */
    .stDataFrame {
        border: 1px solid #E5E3DE !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }

    /* ── Info / Alert Boxes ───────────────────────────────── */
    div[data-testid="stInfo"] {
        background: #F0EEE9 !important;
        border: 1px solid #D8D6D1 !important;
        border-radius: 8px !important;
        color: #1C1C1E !important;
    }

    /* ── Dividers ─────────────────────────────────────────── */
    hr {
        border: none !important;
        border-top: 1px solid #E5E3DE !important;
        margin: 24px 0 !important;
    }

    /* ── Result Cards ─────────────────────────────────────── */
    .result-positive {
        background: #FFF5F5;
        border: 1px solid #F5C6C6;
        border-left: 4px solid #C0392B;
        border-radius: 10px;
        padding: 24px 28px;
        color: #1C1C1E;
        font-family: 'DM Sans', sans-serif;
    }
    .result-negative {
        background: #F5FBF5;
        border: 1px solid #B8DDB8;
        border-left: 4px solid #27AE60;
        border-radius: 10px;
        padding: 24px 28px;
        color: #1C1C1E;
        font-family: 'DM Sans', sans-serif;
    }
    .bmi-card {
        background: #FFFFFF;
        border: 1px solid #E5E3DE;
        border-radius: 10px;
        padding: 13px 20px;
        color: #1C1C1E;
        font-family: 'DM Sans', sans-serif;
        font-size: 14px;
        margin-top: 10px;
    }
    .sidebar-wordmark {
        font-family: 'DM Serif Display', Georgia, serif;
        color: #1C1C1E;
        font-size: 17px;
        padding: 8px 0 2px 0;
        letter-spacing: -0.01em;
    }
    .field-label {
        font-family: 'DM Sans', sans-serif;
        color: #555;
        font-size: 12px;
        font-weight: 500;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 4px;
        margin-top: 16px;
    }
    .field-hint {
        font-family: 'DM Sans', sans-serif;
        color: #aaa;
        font-size: 11px;
        margin-top: 4px;
        margin-bottom: 2px;
    }
    .section-label {
        font-family: 'DM Sans', sans-serif;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #aaa;
        padding-bottom: 10px;
        border-bottom: 1px solid #E5E3DE;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD MODEL & DATA ─────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('model_results.pkl', 'rb') as f:
        results = pickle.load(f)
    return model, scaler, results

model, scaler, data = load_model()
df = data['df']

# ── CLEAN ZERO VALUES ─────────────────────────────────────────
# In the Pima dataset, zeros in these columns are physiologically impossible
# and represent missing data — replace with NaN for accurate stats/charts
ZERO_INVALID_COLS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_clean = df.copy()
df_clean[ZERO_INVALID_COLS] = df_clean[ZERO_INVALID_COLS].replace(0, np.nan)

# ── HELPER FUNCTIONS ──────────────────────────────────────────
def get_bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight", "#E67E22"
    elif bmi < 25:
        return "Normal weight", "#27AE60"
    elif bmi < 30:
        return "Overweight", "#E67E22"
    else:
        return "Obese", "#C0392B"

def get_risk_level(prob):
    if prob < 30:
        return "Low Risk", "#27AE60"
    elif prob < 60:
        return "Moderate Risk", "#E67E22"
    else:
        return "High Risk", "#C0392B"

LEGEND_STYLE = dict(
    bgcolor='rgba(255,255,255,0.95)',
    bordercolor='#E5E3DE',
    borderwidth=1
)

DEFAULT_XAXIS = dict(
    tickfont=dict(color='#555', size=11),
    title_font=dict(color='#777', size=12),
    gridcolor='#E5E3DE',
    linecolor='#D8D6D1',
)
DEFAULT_YAXIS = dict(
    tickfont=dict(color='#555', size=11),
    title_font=dict(color='#777', size=12),
    gridcolor='#E5E3DE',
    linecolor='#D8D6D1',
)

def plotly_layout(title=None):
    base = dict(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(247,246,243,0.5)',
        font=dict(color='#555', family='DM Sans'),
        margin=dict(t=54, b=48, l=60, r=36),
    )
    if title:
        base['title'] = dict(
            text=title,
            font=dict(color='#1C1C1E', size=13, family='DM Sans'),
            x=0
        )
    return base

# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-wordmark">Diabetes Risk Assessment</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#aaa;font-size:11px;letter-spacing:0.06em;margin-top:2px">Clinical Decision Support</p>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("Navigation", [
        "Dashboard",
        "Data Explorer",
        "Risk Assessment",
        "Model Performance"
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown('<p style="color:#aaa;font-size:11px;letter-spacing:0.08em;text-transform:uppercase">Dataset</p>', unsafe_allow_html=True)
    diabetic = int(df['Outcome'].sum())
    healthy  = int(len(df) - diabetic)
    zero_counts = {c: int((df[c] == 0).sum()) for c in ZERO_INVALID_COLS}
    total_zeros = sum(zero_counts.values())
    st.info(f"**{len(df)}** total patients")
    st.info(f"**{diabetic}** diabetic  ·  **{healthy}** healthy")
    st.markdown("---")
    st.markdown('<p style="color:#aaa;font-size:11px;letter-spacing:0.08em;text-transform:uppercase">Best Model</p>', unsafe_allow_html=True)

    # ── Compute clinical metrics from confusion matrix ──────────
    _y_pred_sb = model.predict(data['X_test'])
    _cm_sb     = confusion_matrix(data['y_test'], _y_pred_sb)
    _tn, _fp, _fn, _tp = _cm_sb.ravel()
    _sensitivity  = _tp / (_tp + _fn) * 100 if (_tp + _fn) > 0 else 0
    _specificity  = _tn / (_tn + _fp) * 100 if (_tn + _fp) > 0 else 0
    _accuracy     = data['best_accuracy'] * 100
    _baseline     = (len(data['y_test']) - data['y_test'].sum()) / len(data['y_test']) * 100

    def _bar(val, warn=False):
        colour = "#E67E22" if warn else "#27AE60"
        return (
            f'<div style="height:4px;background:#E5E3DE;border-radius:2px;margin-top:3px">'
            f'<div style="width:{val:.1f}%;height:4px;background:{colour};border-radius:2px"></div>'
            f'</div>'
        )

    st.markdown(f"""
    <div style="background:#FFFFFF;border:1px solid #E5E3DE;border-radius:10px;padding:14px 16px">
        <div style="font-size:14px;font-weight:500;color:#27AE60;margin-bottom:2px">
            {data['best_name']} <span style="background:#EEF7EE;color:#27AE60;font-size:11px;
            font-weight:500;padding:2px 7px;border-radius:10px;margin-left:4px">★ Best</span>
        </div>
        <div style="margin-top:10px;display:flex;flex-direction:column;gap:8px">
            <div>
                <div style="display:flex;justify-content:space-between">
                    <span style="font-size:12px;color:#888">Accuracy</span>
                    <span style="font-size:12px;font-weight:500;color:#1C1C1E">{_accuracy:.2f}%</span>
                </div>
                {_bar(_accuracy)}
                <div style="font-size:10px;color:#bbb;margin-top:2px">Baseline (always healthy) = {_baseline:.1f}%</div>
            </div>
            <div>
                <div style="display:flex;justify-content:space-between">
                    <span style="font-size:12px;color:#888">Sensitivity</span>
                    <span style="font-size:12px;font-weight:500;color:#1C1C1E">{_sensitivity:.1f}%</span>
                </div>
                {_bar(_sensitivity, warn=True)}
                <div style="font-size:10px;color:#bbb;margin-top:2px">Diabetics correctly caught</div>
            </div>
            <div>
                <div style="display:flex;justify-content:space-between">
                    <span style="font-size:12px;color:#888">Specificity</span>
                    <span style="font-size:12px;font-weight:500;color:#1C1C1E">{_specificity:.1f}%</span>
                </div>
                {_bar(_specificity)}
                <div style="font-size:10px;color:#bbb;margin-top:2px">Healthy patients cleared</div>
            </div>
        </div>
        <div style="margin-top:10px;background:#FFF8F0;border-left:3px solid #E67E22;border-radius:0 6px 6px 0;
                    padding:7px 9px;font-size:11px;color:#888;line-height:1.5">
            Sensitivity prioritised — missed cases carry higher clinical risk.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.title("Diabetes Risk Assessment")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Patients", len(df))
    with col2:
        st.metric("Diabetic", diabetic)
    with col3:
        st.metric("Healthy", healthy)
    with col4:
        st.metric("Model Accuracy", f"{data['best_accuracy']*100:.2f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            values=[healthy, diabetic],
            names=['Healthy', 'Diabetic'],
            color=['Healthy', 'Diabetic'],
            color_discrete_map={'Healthy': '#27AE60', 'Diabetic': '#C0392B'},
            hole=0.5
        )
        fig.update_traces(
            textfont_size=13,
            textfont_color='white',
            marker=dict(line=dict(color='#F7F6F3', width=2))
        )
        fig.update_layout(
            **plotly_layout("Outcome Distribution"),
            height=340,
            xaxis=DEFAULT_XAXIS,
            yaxis=DEFAULT_YAXIS,
            legend=dict(
                title='',
                font=dict(color='#555', size=12),
                bgcolor='rgba(255,255,255,0.95)',
                bordercolor='#E5E3DE',
                borderwidth=1
            )
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        df_plot = df.copy()
        df_plot['Diagnosis'] = df_plot['Outcome'].map({0: 'Healthy', 1: 'Diabetic'})
        fig = px.histogram(
            df_plot, x='Age', color='Diagnosis',
            color_discrete_map={'Healthy': '#27AE60', 'Diabetic': '#C0392B'},
            labels={'Age': 'Patient Age', 'count': 'Number of Patients'},
            barmode='overlay', opacity=0.75,
            category_orders={'Diagnosis': ['Healthy', 'Diabetic']}
        )
        fig.update_layout(
            **plotly_layout("Age Distribution by Outcome"),
            height=340,
            xaxis={**DEFAULT_XAXIS, 'title': 'Patient Age'},
            yaxis={**DEFAULT_YAXIS, 'title': 'Number of Patients'},
            legend=dict(title='', x=0.72, y=0.98,
                        font=dict(color='#555', size=12),
                        bgcolor='rgba(255,255,255,0.95)',
                        bordercolor='#E5E3DE', borderwidth=1)
        )
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        df_scatter = df_clean.copy()
        df_scatter['Diagnosis'] = df_scatter['Outcome'].map({0: 'Healthy', 1: 'Diabetic'})
        fig = px.scatter(
            df_scatter, x='Glucose', y='BMI',
            color='Diagnosis',
            color_discrete_map={'Healthy': '#27AE60', 'Diabetic': '#C0392B'},
            opacity=0.6,
            labels={'Glucose': 'Glucose (mg/dL)', 'BMI': 'BMI (kg/m²)'}
        )
        fig.update_layout(
            **plotly_layout("Glucose vs BMI"),
            height=340,
            xaxis={**DEFAULT_XAXIS, 'title': 'Glucose (mg/dL)'},
            yaxis={**DEFAULT_YAXIS, 'title': 'BMI (kg/m²)'},
            legend=dict(title='', font=dict(color='#555', size=12), **LEGEND_STYLE)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        features = ['Glucose', 'BMI', 'Age', 'BloodPressure']
        feature_labels = ['Glucose', 'BMI', 'Age', 'Blood Pressure']
        diabetic_avg = df_clean[df_clean['Outcome']==1][features].mean()
        healthy_avg  = df_clean[df_clean['Outcome']==0][features].mean()
        fig = go.Figure(data=[
            go.Bar(name='Diabetic', x=feature_labels, y=diabetic_avg,
                   marker_color='#C0392B', marker_line_width=0),
            go.Bar(name='Healthy', x=feature_labels, y=healthy_avg,
                   marker_color='#27AE60', marker_line_width=0)
        ])
        fig.update_layout(
            **plotly_layout("Feature Averages by Outcome"),
            barmode='group',
            height=340,
            xaxis={**DEFAULT_XAXIS, 'title': 'Feature'},
            yaxis={**DEFAULT_YAXIS, 'title': 'Average Value'},
            legend=dict(title='', font=dict(color='#555', size=12), **LEGEND_STYLE)
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-label">Key Medical Indicators</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        fig = px.box(df_clean, y='Glucose', color='Outcome',
                     color_discrete_map={0: '#27AE60', 1: '#C0392B'},
                     labels={'Outcome': 'Diagnosis', 'Glucose': 'Glucose (mg/dL)'})
        fig.update_layout(
            **plotly_layout("Glucose Levels"),
            height=300,
            showlegend=False,
            xaxis=DEFAULT_XAXIS,
            yaxis={**DEFAULT_YAXIS, 'title': 'Glucose (mg/dL)'}
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.box(df_clean, y='BMI', color='Outcome',
                     color_discrete_map={0: '#27AE60', 1: '#C0392B'},
                     labels={'Outcome': 'Diagnosis', 'BMI': 'BMI (kg/m²)'})
        fig.update_layout(
            **plotly_layout("BMI Distribution"),
            height=300,
            showlegend=False,
            xaxis=DEFAULT_XAXIS,
            yaxis={**DEFAULT_YAXIS, 'title': 'BMI (kg/m²)'}
        )
        st.plotly_chart(fig, use_container_width=True)
    with col3:
        fig = px.box(df_clean, y='BloodPressure', color='Outcome',
                     color_discrete_map={0: '#27AE60', 1: '#C0392B'},
                     labels={'Outcome': 'Diagnosis', 'BloodPressure': 'Blood Pressure (mmHg)'})
        fig.update_layout(
            **plotly_layout("Blood Pressure"),
            height=300,
            showlegend=False,
            xaxis=DEFAULT_XAXIS,
            yaxis={**DEFAULT_YAXIS, 'title': 'Blood Pressure (mmHg)'}
        )
        st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════
# PAGE 2 — DATA EXPLORER
# ════════════════════════════════════════════════════════════
elif page == "Data Explorer":
    st.title("Data Explorer")
    st.markdown('<p style="color:#888;font-size:15px;margin-top:-8px;margin-bottom:24px">Browse and filter the underlying patient dataset</p>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        outcome_filter = st.selectbox("Filter by Diagnosis",
            ["All Patients", "Diabetic Only", "Healthy Only"])
    with col2:
        age_min = int(df['Age'].min())
        age_max = int(df['Age'].max())
        age_range = st.slider("Filter by Age", age_min, age_max, (age_min, age_max))
    with col3:
        gluc_min = int(df['Glucose'].min())
        gluc_max = int(df['Glucose'].max())
        glucose_range = st.slider("Filter by Glucose", gluc_min, gluc_max, (gluc_min, gluc_max))

    filtered = df.copy()
    if outcome_filter == "Diabetic Only":
        filtered = filtered[filtered['Outcome'] == 1]
    elif outcome_filter == "Healthy Only":
        filtered = filtered[filtered['Outcome'] == 0]
    filtered = filtered[
        (filtered['Age'] >= age_range[0]) &
        (filtered['Age'] <= age_range[1]) &
        (filtered['Glucose'] >= glucose_range[0]) &
        (filtered['Glucose'] <= glucose_range[1])
    ]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Filtered Patients", len(filtered))
    with col2:
        st.metric("Diabetic", int(filtered['Outcome'].sum()))
    with col3:
        st.metric("Healthy", int(len(filtered) - filtered['Outcome'].sum()))

    display_df = filtered.copy()
    display_df['Outcome'] = display_df['Outcome'].map({0: 'Healthy', 1: 'Diabetic'})
    st.dataframe(display_df, use_container_width=True, height=340)

    st.markdown("---")
    st.markdown(
        f'<div style="background:#FFF8EE;border:1px solid #F5DFA0;border-left:4px solid #E67E22;'
        f'border-radius:8px;padding:12px 16px;font-size:13px;color:#555;margin-bottom:16px">'
        f'<strong style="color:#E67E22">Data Quality Note</strong> — {total_zeros} zero values '
        f'across physiologically impossible fields '
        f'({", ".join(f"{c}: {n}" for c, n in zero_counts.items() if n > 0)}) '
        f'have been treated as missing (NaN) for accurate statistics, charts, and correlations.</div>',
        unsafe_allow_html=True
    )
    # Use cleaned data for correlation — raw zeros distort correlations
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    corr = df_clean[numeric_cols].corr().round(3)
    fig = px.imshow(
        corr,
        text_auto='.2f',
        aspect="auto",
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1,
        x=numeric_cols,
        y=numeric_cols
    )
    fig.update_layout(
        **plotly_layout("Feature Correlation Heatmap"),
        height=500,
        xaxis=dict(**DEFAULT_XAXIS, tickangle=-30),
        yaxis=dict(**DEFAULT_YAXIS),
        coloraxis_colorbar=dict(
            tickfont=dict(color='#555'),
            title=dict(font=dict(color='#555'))
        )
    )
    fig.update_traces(textfont_size=10)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    feature = st.selectbox("Select Feature to Analyse",
        ['Glucose', 'BMI', 'Age', 'BloodPressure',
         'Insulin', 'SkinThickness', 'Pregnancies', 'DiabetesPedigreeFunction'])
    df_box = df_clean.copy()
    df_box['Diagnosis'] = df_box['Outcome'].map({0: 'Healthy', 1: 'Diabetic'})

    # Friendly axis labels for the selected feature
    feature_units = {
        'Glucose': 'Glucose (mg/dL)',
        'BMI': 'BMI (kg/m²)',
        'Age': 'Age (years)',
        'BloodPressure': 'Blood Pressure (mmHg)',
        'Insulin': 'Insulin (µU/mL)',
        'SkinThickness': 'Skin Thickness (mm)',
        'Pregnancies': 'Number of Pregnancies',
        'DiabetesPedigreeFunction': 'Diabetes Pedigree Function'
    }
    y_label = feature_units.get(feature, feature)

    fig = px.box(
        df_box, x='Diagnosis', y=feature,
        color='Diagnosis',
        color_discrete_map={'Healthy': '#27AE60', 'Diabetic': '#C0392B'},
        points='outliers',
        labels={'Diagnosis': 'Diagnosis', feature: y_label}
    )
    fig.update_layout(
        **plotly_layout(f"{feature} — Distribution by Diagnosis"),
        height=400,
        xaxis={**DEFAULT_XAXIS, 'title': 'Diagnosis'},
        yaxis={**DEFAULT_YAXIS, 'title': y_label},
        legend=dict(title='', font=dict(color='#555', size=12), **LEGEND_STYLE)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-label">Dataset Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df_clean.describe().round(2), use_container_width=True)

# ════════════════════════════════════════════════════════════
# PAGE 3 — RISK ASSESSMENT
# ════════════════════════════════════════════════════════════
elif page == "Risk Assessment":
    st.title("Risk Assessment")
    st.markdown('<p style="color:#888;font-size:15px;margin-top:-8px;margin-bottom:24px">Enter patient measurements to generate an AI-assisted diabetes risk prediction</p>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="section-label">Patient Information</div>', unsafe_allow_html=True)

        st.markdown('<div class="field-label">Pregnancies</div>', unsafe_allow_html=True)
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=17, value=3,
            step=1, label_visibility="collapsed")
        st.markdown('<div class="field-hint">Number of times pregnant · Range: 0 – 17</div>', unsafe_allow_html=True)

        st.markdown('<div class="field-label">Age</div>', unsafe_allow_html=True)
        age = st.number_input("Age", min_value=21, max_value=81, value=33,
            step=1, label_visibility="collapsed")
        st.markdown('<div class="field-hint">Patient age in years · Range: 21 – 81</div>', unsafe_allow_html=True)

        st.markdown('<div class="field-label">Plasma Glucose (mg/dL)</div>', unsafe_allow_html=True)
        glucose = st.number_input("Glucose", min_value=50, max_value=200, value=121,
            step=1, label_visibility="collapsed")
        st.markdown('<div class="field-hint">2-hour oral glucose tolerance test · Normal: 70 – 100 mg/dL</div>', unsafe_allow_html=True)

        st.markdown('<div class="field-label">Diastolic Blood Pressure (mmHg)</div>', unsafe_allow_html=True)
        blood_pressure = st.number_input("Blood Pressure", min_value=30, max_value=130, value=72,
            step=1, label_visibility="collapsed")
        st.markdown('<div class="field-hint">Normal resting diastolic: 60 – 80 mmHg</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-label">Clinical Measurements</div>', unsafe_allow_html=True)

        st.markdown('<div class="field-label">BMI (kg/m²)</div>', unsafe_allow_html=True)
        bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=32.5,
            step=0.1, format="%.1f", label_visibility="collapsed")
        st.markdown('<div class="field-hint">Body Mass Index · Normal: 18.5 – 24.9</div>', unsafe_allow_html=True)

        # FIX: Corrected skin thickness range to realistic clinical values (0–99 mm)
        st.markdown('<div class="field-label">Triceps Skin Fold Thickness (mm)</div>', unsafe_allow_html=True)
        skin_thickness = st.number_input("Skin Thickness", min_value=0.0, max_value=99.0, value=20.0,
            step=0.5, format="%.1f", label_visibility="collapsed")
        st.markdown('<div class="field-hint">Triceps skinfold · Typical range: 5 – 60 mm · Dataset mean: ~20 mm</div>', unsafe_allow_html=True)

        st.markdown('<div class="field-label">Serum Insulin (µU/mL)</div>', unsafe_allow_html=True)
        insulin = st.number_input("Insulin", min_value=0, max_value=900, value=119,
            step=1, label_visibility="collapsed")
        st.markdown('<div class="field-hint">2-hour serum insulin · Normal: 16 – 166 µU/mL</div>', unsafe_allow_html=True)

        st.markdown('<div class="field-label">Diabetes Pedigree Function</div>', unsafe_allow_html=True)
        dpf = st.number_input("DPF", min_value=0.05, max_value=2.50, value=0.47,
            step=0.01, format="%.2f", label_visibility="collapsed")
        st.markdown('<div class="field-hint">Genetic risk score from family history · Average: ~0.47</div>', unsafe_allow_html=True)

    bmi_label, bmi_color = get_bmi_category(bmi)
    st.markdown(
        f'<div class="bmi-card">BMI Classification: '
        f'<span style="color:{bmi_color};font-weight:600">{bmi_label}</span>'
        f'&nbsp;&nbsp;<span style="color:#aaa">({bmi:.1f} kg/m²)</span></div>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    predict_btn = st.button("Generate Risk Assessment", use_container_width=True)

    if predict_btn:
        input_data   = np.array([[pregnancies, glucose, blood_pressure,
                                   skin_thickness, insulin, bmi, dpf, age]])
        input_scaled = scaler.transform(input_data)
        prediction   = model.predict(input_scaled)[0]
        probability  = model.predict_proba(input_scaled)[0]
        risk_pct     = round(probability[1] * 100, 1)
        risk_label, risk_color = get_risk_level(risk_pct)

        st.markdown("---")
        st.markdown('<div class="section-label">Prediction Result</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            if prediction == 1:
                st.markdown(f"""
                <div class="result-positive">
                    <div style="font-size:11px;font-weight:600;color:#C0392B;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:6px">Positive Indication</div>
                    <div style="font-size:24px;font-weight:600;color:#1C1C1E;font-family:'DM Serif Display',serif;line-height:1.25;margin-bottom:16px">Diabetic Risk<br>Detected</div>
                    <div style="padding-top:16px;border-top:1px solid #F5C6C6">
                        <div style="font-size:11px;color:#aaa;letter-spacing:0.06em;text-transform:uppercase;margin-bottom:4px">Risk Level</div>
                        <div style="font-size:20px;font-weight:600;color:{risk_color}">{risk_label} &mdash; {risk_pct}%</div>
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-negative">
                    <div style="font-size:11px;font-weight:600;color:#27AE60;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:6px">Negative Indication</div>
                    <div style="font-size:24px;font-weight:600;color:#1C1C1E;font-family:'DM Serif Display',serif;line-height:1.25;margin-bottom:16px">No Diabetes<br>Detected</div>
                    <div style="padding-top:16px;border-top:1px solid #B8DDB8">
                        <div style="font-size:11px;color:#aaa;letter-spacing:0.06em;text-transform:uppercase;margin-bottom:4px">Risk Level</div>
                        <div style="font-size:20px;font-weight:600;color:{risk_color}">{risk_label} &mdash; {risk_pct}%</div>
                    </div>
                </div>""", unsafe_allow_html=True)

        with col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_pct,
                title={'text': "Diabetes Probability",
                       'font': {'color': '#888', 'size': 12, 'family': 'DM Sans'}},
                number={'font': {'color': '#1C1C1E', 'size': 36, 'family': 'DM Sans'},
                        'suffix': '%'},
                gauge={
                    'axis': {'range': [0, 100],
                             'tickcolor': '#ccc',
                             'tickfont': {'color': '#bbb', 'size': 10}},
                    'bar': {'color': risk_color, 'thickness': 0.22},
                    'bgcolor': '#F7F6F3',
                    'bordercolor': '#E5E3DE',
                    'borderwidth': 1,
                    'steps': [
                        {'range': [0,  30], 'color': '#EEF7EE'},
                        {'range': [30, 60], 'color': '#FEF9EE'},
                        {'range': [60, 100],'color': '#FEF0EE'}
                    ],
                    'threshold': {
                        'line': {'color': '#bbb', 'width': 1},
                        'thickness': 0.65, 'value': 50
                    }
                }
            ))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='#555',
                height=280,
                margin=dict(t=50, b=10, l=20, r=20)
            )
            st.plotly_chart(fig, use_container_width=True)

        with col3:
            fig = go.Figure(go.Bar(
                x=['Healthy', 'Diabetic'],
                y=[round(probability[0]*100, 1), round(probability[1]*100, 1)],
                marker_color=['#27AE60', '#C0392B'],
                marker_line_width=0,
                text=[f"{round(probability[0]*100,1)}%", f"{round(probability[1]*100,1)}%"],
                textposition='outside',
                textfont=dict(color='#555', size=14, family='DM Sans')
            ))
            fig.update_layout(
                **plotly_layout("Model Confidence"),
                yaxis=dict(**DEFAULT_YAXIS, range=[0, 115], showgrid=True, title='Probability (%)'),
                xaxis=dict(**DEFAULT_XAXIS),
                height=280
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        features_compare = ['Glucose', 'BMI', 'BloodPressure', 'SkinThickness', 'Insulin', 'Age']
        feature_display  = ['Glucose', 'BMI', 'Blood Pressure', 'Skin Thickness', 'Insulin', 'Age']
        patient_vals = [glucose, bmi, blood_pressure, skin_thickness, insulin, age]
        avg_vals = [round(df[c].mean(), 1) for c in features_compare]
        fig = go.Figure(data=[
            go.Bar(name='This Patient', x=feature_display, y=patient_vals,
                   marker_color='#2C5F8A', marker_line_width=0),
            go.Bar(name='Dataset Average', x=feature_display, y=avg_vals,
                   marker_color='#C8C0AE', marker_line_width=0)
        ])
        fig.update_layout(
            **plotly_layout("Patient vs Dataset Average"),
            barmode='group',
            height=340,
            xaxis={**DEFAULT_XAXIS, 'title': 'Feature'},
            yaxis={**DEFAULT_YAXIS, 'title': 'Value'},
            legend=dict(title='', font=dict(color='#555', size=12), **LEGEND_STYLE)
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.markdown('<div class="section-label">Full Patient Summary</div>', unsafe_allow_html=True)
        summary_data = {
            'Measurement': ['Pregnancies', 'Glucose (mg/dL)', 'Blood Pressure (mmHg)',
                            'Skin Thickness (mm)', 'Insulin (µU/mL)', 'BMI',
                            'Diabetes Pedigree', 'Age'],
            'Patient Value': [pregnancies, glucose, blood_pressure,
                              skin_thickness, insulin, bmi, dpf, age],
            'Dataset Average': [
                round(df['Pregnancies'].mean(), 1),
                round(df['Glucose'].mean(), 1),
                round(df['BloodPressure'].mean(), 1),
                round(df['SkinThickness'].mean(), 1),
                round(df['Insulin'].mean(), 1),
                round(df['BMI'].mean(), 1),
                round(df['DiabetesPedigreeFunction'].mean(), 3),
                round(df['Age'].mean(), 1)
            ],
            'Status': []
        }
        for pv, av in zip(summary_data['Patient Value'], summary_data['Dataset Average']):
            if pv > av * 1.1:
                summary_data['Status'].append('Above average')
            elif pv < av * 0.9:
                summary_data['Status'].append('Below average')
            else:
                summary_data['Status'].append('Within normal range')
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True)

        st.markdown("""
        <div style="background:#FAFAF8;border:1px solid #E5E3DE;border-radius:10px;padding:14px 18px;margin-top:14px">
            <span style="font-size:12px;color:#999;font-family:'DM Sans',sans-serif">
            <strong style="color:#888">Clinical Disclaimer</strong> — This tool provides a statistical risk estimate only and is not a substitute for professional medical diagnosis. Always consult a qualified healthcare provider.
            </span>
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# PAGE 4 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════
elif page == "Model Performance":
    st.title("Model Performance")
    st.markdown('<p style="color:#888;font-size:15px;margin-top:-8px;margin-bottom:24px">Evaluation metrics across all trained classification models</p>', unsafe_allow_html=True)
    st.markdown("---")

    models_names = list(data['results'].keys())
    accuracies   = [v * 100 for v in data['results'].values()]
    # FIX: Use distinct, visible colors — best model highlighted in dark, others in muted blue-grey
    colors = ['#1C1C1E' if n == data['best_name'] else '#7B9EBE' for n in models_names]

    fig = go.Figure(go.Bar(
        x=models_names,
        y=accuracies,
        marker_color=colors,
        marker_line_width=0,
        text=[f"{a:.2f}%{'  ★ Best' if n == data['best_name'] else ''}"
              for a, n in zip(accuracies, models_names)],
        textposition='outside',
        textfont=dict(color='#555', size=13, family='DM Sans')
    ))
    fig.update_layout(
        **plotly_layout("Model Accuracy Comparison"),
        yaxis=dict(
            **DEFAULT_YAXIS,
            range=[60, 85],
            title=dict(text='Accuracy (%)', font=dict(color='#777'))
        ),
        xaxis=dict(**DEFAULT_XAXIS),
        height=360
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Best Model", data['best_name'])
    with col2:
        st.metric("Best Accuracy", f"{data['best_accuracy']*100:.2f}%")
    with col3:
        worst = min(data['results'].values()) * 100
        st.metric("Lowest Accuracy", f"{worst:.2f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        y_pred = model.predict(data['X_test'])
        cm     = confusion_matrix(data['y_test'], y_pred)
        fig = px.imshow(
            cm, text_auto=True, aspect="auto",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['Healthy', 'Diabetic'], y=['Healthy', 'Diabetic'],
            color_continuous_scale=[[0,'#F7F6F3'],[1,'#1C1C1E']],
            zmin=0
        )
        fig.update_layout(
            **plotly_layout("Confusion Matrix"),
            height=360,
            xaxis=dict(
                **DEFAULT_XAXIS,
                title='Predicted',
            ),
            yaxis=dict(
                **DEFAULT_YAXIS,
                title='Actual',
            ),
            coloraxis_colorbar=dict(
                title='Count',
                tickfont=dict(color='#555'),
                title_font=dict(color='#555')
            )
        )
        fig.update_traces(textfont_size=18)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Diagonal = correct predictions · Off-diagonal = errors")
        # Clinical warning: highlight false negative rate
        fn = cm[1][0]  # actual diabetic, predicted healthy
        total_diabetic = cm[1].sum()
        fn_rate = fn / total_diabetic * 100 if total_diabetic > 0 else 0
        st.markdown(
            f'<div style="background:#FFF5F5;border:1px solid #F5C6C6;border-left:4px solid #C0392B;'
            f'border-radius:8px;padding:10px 14px;font-size:12px;color:#555;margin-top:6px">'
            f'<strong style="color:#C0392B">Clinical Note</strong> — {fn} of {total_diabetic} diabetic '
            f'patients were missed (false negative rate: {fn_rate:.1f}%). '
            f'In a medical context, missed cases carry higher risk than false alarms.</div>',
            unsafe_allow_html=True
        )

    with col2:
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feat_df = pd.DataFrame({
                'Feature': data['feature_names'],
                'Importance': importance
            }).sort_values('Importance', ascending=True)
            fig = px.bar(
                feat_df, x='Importance', y='Feature', orientation='h',
                color='Importance',
                color_continuous_scale=[[0,'#D4C8B4'],[1,'#1C1C1E']],
                text=feat_df['Importance'].apply(lambda x: f'{x:.3f}'),
                labels={'Feature': 'Feature', 'Importance': 'Importance Score'}
            )
            fig.update_layout(
                **plotly_layout("Feature Importance"),
                height=360,
                xaxis=dict(
                    **DEFAULT_XAXIS,
                    title='Importance Score',
                ),
                yaxis=dict(
                    **DEFAULT_YAXIS,
                    title='',
                    automargin=True
                ),
                coloraxis_colorbar=dict(
                    title='Score',
                    tickfont=dict(color='#555'),
                    title_font=dict(color='#555')
                )
            )
            fig.update_traces(textposition='outside', textfont=dict(color='#555'))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Higher value = greater influence on the prediction")

    st.markdown("---")
    y_pred  = model.predict(data['X_test'])
    report  = classification_report(data['y_test'], y_pred,
                                    target_names=['Healthy', 'Diabetic'],
                                    output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(3)
    st.markdown('<div class="section-label">Classification Report</div>', unsafe_allow_html=True)
    st.dataframe(report_df, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:14px;margin:4px 0 20px 0">
        <div style="background:#FFFFFF;border:1px solid #E5E3DE;border-radius:10px;padding:18px">
            <div style="font-size:11px;font-weight:600;color:#aaa;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:8px">Precision</div>
            <div style="color:#1C1C1E;font-size:13px;line-height:1.65">Of all patients flagged as diabetic, how many truly were? Higher = fewer false alarms.</div>
        </div>
        <div style="background:#FFFFFF;border:1px solid #E5E3DE;border-radius:10px;padding:18px">
            <div style="font-size:11px;font-weight:600;color:#aaa;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:8px">Recall</div>
            <div style="color:#1C1C1E;font-size:13px;line-height:1.65">Of all actual diabetic patients, how many did the model catch? Higher = fewer missed cases.</div>
        </div>
        <div style="background:#FFFFFF;border:1px solid #E5E3DE;border-radius:10px;padding:18px">
            <div style="font-size:11px;font-weight:600;color:#aaa;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:8px">F1-Score</div>
            <div style="color:#1C1C1E;font-size:13px;line-height:1.65">Harmonic mean of precision and recall — the best single number for overall quality.</div>
        </div>
        <div style="background:#FFFFFF;border:1px solid #E5E3DE;border-radius:10px;padding:18px">
            <div style="font-size:11px;font-weight:600;color:#aaa;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:8px">Support</div>
            <div style="color:#1C1C1E;font-size:13px;line-height:1.65">Number of real patients in each class used to compute the metrics above.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    total = len(df)
    train_size = int(total * 0.8)
    test_size  = total - train_size
    fig = go.Figure(go.Bar(
        x=['Training', 'Testing'],
        y=[train_size, test_size],
        marker_color=['#1C1C1E', '#7B9EBE'],
        marker_line_width=0,
        text=[f'{train_size} patients (80%)', f'{test_size} patients (20%)'],
        textposition='auto',
        textfont=dict(color='white', size=13, family='DM Sans')
    ))
    fig.update_layout(
        **plotly_layout("Train / Test Split"),
        height=260,
        xaxis=dict(**DEFAULT_XAXIS),
        yaxis=dict(
            **DEFAULT_YAXIS,
            title='Number of Patients',
        ),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style="background:#FFFFFF;border:1px solid #E5E3DE;border-radius:12px;padding:28px 32px;margin-top:4px">
        <div style="font-size:18px;font-weight:400;color:#1C1C1E;font-family:'DM Serif Display',serif;margin-bottom:22px">About This Project</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:28px">
            <div>
                <div style="font-size:11px;font-weight:600;color:#aaa;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:10px">Dataset</div>
                <div style="color:#1C1C1E;font-size:13px;line-height:1.9">
                    <b>Name:</b> Pima Indians Diabetes Database<br>
                    <b>Source:</b> UCI Machine Learning Repository<br>
                    <b>Records:</b> 768 real patient records<br>
                    <b>Features:</b> 8 clinical measurements<br>
                    <b>Target:</b> Binary — Diabetic / Healthy
                </div>
            </div>
            <div>
                <div style="font-size:11px;font-weight:600;color:#aaa;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:10px">Methodology</div>
                <div style="color:#1C1C1E;font-size:13px;line-height:1.9">
                    <b>Algorithm:</b> Random Forest Classifier<br>
                    <b>Split:</b> 80% train / 20% test<br>
                    <b>Compared:</b> Random Forest, Logistic Regression, SVM<br>
                    <b>Best Accuracy:</b> 76.6%<br>
                    <b>Preprocessing:</b> StandardScaler normalisation
                </div>
            </div>
        </div>
        <div style="margin-top:22px">
            <div style="font-size:11px;font-weight:600;color:#aaa;letter-spacing:0.09em;text-transform:uppercase;margin-bottom:10px">Key Findings</div>
            <div style="color:#1C1C1E;font-size:13px;line-height:1.9">
                Glucose level is the strongest predictor (importance: 0.262), followed by BMI (0.163). Age and Diabetes Pedigree Function also carry significant weight. Random Forest outperformed both Logistic Regression and SVM on this dataset.
            </div>
        </div>
        <div style="margin-top:22px;padding-top:16px;border-top:1px solid #E5E3DE;color:#bbb;font-size:11px;letter-spacing:0.04em">
            Built with Python · Streamlit · Scikit-learn · Plotly &nbsp;|&nbsp; Dataset: Pima Indians Diabetes Database (UCI ML Repository)
        </div>
    </div>
    """, unsafe_allow_html=True)