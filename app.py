import streamlit as st
import pandas as pd
import pickle
import xgboost as xgb
import plotly.graph_objects as go
import plotly.express as px
import requests
import time
from streamlit_lottie import st_lottie

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="HR Intelligence Pro", layout="wide", page_icon="🚀")

# --- LOAD ASSETS WITH ERROR HANDLING ---
def load_lottieurl(url):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None

# Newer, more stable Lottie URLs
lottie_hr = load_lottieurl("https://lottie.host/62744383-7d2d-4560-8438-8422115f5d63/pYk039W2wK.json") # HR Management
lottie_ai = load_lottieurl("https://lottie.host/6822557c-f17a-406c-829d-58782a20822b/mYvA0N33eU.json") # AI Robot
lottie_success = load_lottieurl("https://lottie.host/9e102f69-72c0-435a-953e-3f7d1f5e227a/2B6rV87S7r.json") # Success check

def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

local_css("style.css")

# --- LOAD MODEL DATA ---
@st.cache_resource
def load_model_data():
    with open('attrition_model.pkl', 'rb') as f:
        return pickle.load(f)

data = load_model_data()
model = data["model"]
model_columns = data["columns"]

# --- SIDEBAR NAVIGATION ---
with st.sidebar:
    if lottie_ai:
        st_lottie(lottie_ai, height=150, key="sidebar_ai")
    else:
        st.info("🤖 AI Predictor Mode")
        
    st.title("Navigation")
    page = st.radio("Go to:", ["🏠 Home", "🔮 Predictor", "📊 Model Insights"])
    st.markdown("---")

# --- PAGE 1: HOME ---
if page == "🏠 Home":
    # Hero Section
    st.markdown('<div class="hero-section">', unsafe_allow_html=True)
    st.title("🧮 Employee Retention Decision Support")
    st.subheader("Transforming HR Data into Predictive Insights")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    col_text, col_anim = st.columns([1.5, 1])

    with col_text:
        st.markdown("""
        ### 🎯 Objective
        This dashboard is designed for HR Business Partners to proactively manage **Human Capital**. 
        By leveraging the **XGBoost AI engine**, we analyze historical patterns to predict the likelihood of an employee leaving the organization.

        ### 🔍 Key Capabilities
        """)
        
        # Grid of features
        c1, c2 = st.columns(2)
        with c1:
            st.info("**Predictive Scoring**\n\nInstant probability of attrition for individual profiles.")
            st.info("**Risk Segmentation**\n\nCategorization into Low, Medium, and High-risk zones.")
        with c2:
            st.info("**Feature Impact**\n\nIdentification of the primary drivers behind the risk.")
            st.info("**Decision Support**\n\nData-backed foundation for retention interviews.")

    with col_anim:
        if lottie_hr:
            st_lottie(lottie_hr, height=350, key="home_anim")
        else:
            st.image("https://via.placeholder.com/400x300.png?text=HR+Analytics+System")

    # Bottom Statistics/Context
    st.markdown("---")
    st.caption("🚀 Model trained on global HR attrition datasets. Current accuracy: 90.1% | Precision-focused for HR intervention.")

    
# --- PAGE 2: PREDICTOR ---
elif page == "🔮 Predictor":
    st.title("🔮 Employee Risk Assessment")
    
    col_form, col_viz = st.columns([1, 1.5])

    with col_form:
        st.subheader("🛠️ Profile Inputs")
        with st.form("prediction_form"):
            age = st.slider("Age", 18, 60, 35)
            income = st.number_input("Monthly Income ($)", 1000, 20000, 5000)
            overtime = st.selectbox("Overtime Work", ["Yes", "No"])
            distance = st.slider("Distance From Home (km)", 1, 30, 8)
            years_at_co = st.slider("Years at Company", 0, 40, 5)
            
            # The button itself cannot contain a Lottie, but we can animate the result
            submit = st.form_submit_button("LANCER L'ANALYSE")

    with col_viz:
        if submit:
            # --- ANIMATION TRICK ---
            with st.spinner('Analysing data via XGBoost...'):
                time.sleep(1.2) # Artificial delay for effect
                if lottie_success:
                    st_lottie(lottie_success, height=100, key="success_anim")

            # 1. Prepare Data
            input_df = pd.DataFrame(0, index=[0], columns=model_columns)
            input_df['Age'] = age
            input_df['MonthlyIncome'] = income
            input_df['DistanceFromHome'] = distance
            input_df['YearsAtCompany'] = years_at_co
            if 'OverTime' in input_df.columns:
                input_df['OverTime'] = 1 if overtime == "Yes" else 0

            # 2. Prediction
            dmatrix_input = xgb.DMatrix(input_df)
            prediction = model.predict(dmatrix_input)
            prob = float(prediction[0]) 

            # 3. Visualization
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob * 100,
                title = {'text': "Attrition Probability (%)", 'font': {'size': 24, 'color': 'white'}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickcolor': "white"},
                    'bar': {'color': "#00D4FF"},
                    'steps': [
                        {'range': [0, 35], 'color': "#00b894"},
                        {'range': [35, 70], 'color': "#f1c40f"},
                        {'range': [70, 100], 'color': "#d63031"}
                    ],
                }
            ))
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "white"}, height=350)
            st.plotly_chart(fig, use_container_width=True)

            if prob > 0.5:
                st.error(f"🚨 ALERT: High Risk Profile ({prob*100:.1f}%)")
            else:
                st.success(f"✅ STABLE: Low Departure Risk ({prob*100:.1f}%)")
        else:
            st.info("👈 Enter details on the left and click 'Run Analysis'")
# --- PAGE 3: MODEL INSIGHTS ---
# --- PAGE 3: MODEL INSIGHTS ---
elif page == "📊 Model Insights":
    st.title("📊 Model Performance & Explanation")
    
    # KPIs Row
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card"><h3>XGBoost Precision</h3><h2>90.1%</h2></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><h3>Best Objective</h3><h2>binary:logistic</h2></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><h3>Sampling</h3><h2>Weighted</h2></div>', unsafe_allow_html=True)

    st.markdown("---")
    
    # --- FIXED FEATURE IMPORTANCE FOR BOOSTER ---
    st.subheader("🔍 What drives Attrition the most?")
    
    try:
        # For Booster models, we use get_score(). 
        # 'weight' counts how many times a feature is used to split the data.
        score_dict = model.get_score(importance_type='weight')
        
        # Convert dictionary to Series and sort
        importance = pd.Series(score_dict).nlargest(10)
        
        # Create the chart
        fig_imp = px.bar(
            importance, 
            orientation='h', 
            template="plotly_dark", 
            labels={'value': 'Feature Usage (Weight)', 'index': 'Factors'},
            color_discrete_sequence=['#00D4FF']
        )
        fig_imp.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)',
            yaxis={'categoryorder':'total ascending'} # Highest on top
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        
    except Exception as e:
        st.warning(f"Could not calculate feature importance: {e}")