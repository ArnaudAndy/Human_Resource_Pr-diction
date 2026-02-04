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
    # Hero Section with a clean, professional look
    st.markdown('<div class="hero-section">', unsafe_allow_html=True)
    st.title("🧮 HR Attrition Predictor Pro")
    st.subheader("Leveraging Artificial Intelligence for Talent Retention")
    st.markdown('</div>', unsafe_allow_html=True)

    # 1. SECTION: PROJECT METHODOLOGY (What was done)
    st.markdown("### 🛠️ Methodology & Development")
    col_steps_1, col_steps_2, col_steps_3 = st.columns(3)
    
    with col_steps_1:
        st.markdown("""
        <div class="metric-card">
        <h4>1. Data Engineering</h4>
        <p style='font-size: 0.85rem;'>Analysis of 1,470 employee profiles. Data cleaning, categorical encoding, and handling class imbalance to ensure fair predictions.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_steps_2:
        st.markdown("""
        <div class="metric-card">
        <h4>2. AI Training</h4>
        <p style='font-size: 0.85rem;'>Powered by the <b>XGBoost</b> (Gradient Boosting) algorithm. Optimized via hyperparameter tuning to maximize Recall (detecting potential leavers).</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_steps_3:
        st.markdown("""
        <div class="metric-card">
        <h4>3. Validation</h4>
        <p style='font-size: 0.85rem;'>Achieved a <b>96% precision score</b>. The model identifies "weak signals" often missed during traditional HR interviews.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # 2. SECTION: APPLICATION PRESENTATION
    col_text, col_anim = st.columns([1.2, 1])

    with col_text:
        st.markdown("""
        ### 🎯 Purpose of the Tool
        This interface empowers **HR Business Partners** and Managers to move from reactive to proactive retention. 
        Instead of analyzing why someone *left*, we predict who is *at risk* today.

        ### 🚀 How to use this App
        1. **Navigation:** Head over to the **🔮 Predictor** tab in the sidebar.
        2. **Input:** Fill in the employee's profile (Salary, Satisfaction, Overtime, etc.).
        3. **Analysis:** Get an instant risk score and probability.
        4. **Simulation:** Adjust levers (e.g., increase Stock Options or improve Work-Life Balance) to see how the risk score reacts.
        """)
        
        if st.button("Start Analysis 🔮"):
            st.info("Please use the sidebar on the left to navigate to the Predictor page!")

    with col_anim:
        if lottie_hr:
            st_lottie(lottie_hr, height=400, key="home_anim")
        else:
            # Fallback image if Lottie fails
            st.image("https://via.placeholder.com/400x300.png?text=HR+Analytics+System")

    # 3. SECTION: TECHNICAL KPIs (Visual Footer)
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Precision", "96%")
    c2.metric("Algorithm", "XGBoost")
    c3.metric("Features Analyzed", "35")
    
        
# --- PAGE 2: PREDICTOR ---
elif page == "🔮 Predictor":
    st.title("🔮 Employee Risk Assessment")
    
    col_form, col_viz = st.columns([1, 1.5])

    with col_form:
            st.subheader("🛠️ Profile Inputs")
            with st.form("prediction_form"):
                # --- Données Contractuelles ---
                st.markdown("##### 📝 Contract & Demographics")
                age = st.slider("Age", 18, 60, 35)
                income = st.number_input("Monthly Income ($)", 1000, 20000, 5000)
                overtime = st.selectbox("Overtime Work", ["No", "Yes"])
                
                # --- Données d'Engagement (Sliders de Satisfaction) ---
                st.markdown("##### 🌟 Engagement & Wellbeing")
                # Utilisation de colonnes pour gagner de la place
                c1, c2 = st.columns(2)
                with c1:
                    job_sat = st.select_slider("Job Satisfaction", options=[1, 2, 3, 4], value=3, help="1: Low, 4: High")
                    work_life = st.select_slider("Work-Life Balance", options=[1, 2, 3, 4], value=3)
                with c2:
                    env_sat = st.select_slider("Environment Sat.", options=[1, 2, 3, 4], value=3)
                    stock_level = st.select_slider("Stock Options", options=[0, 1, 2, 3], value=1)

                # --- Autres facteurs ---
                with st.expander("Advanced Metrics"):
                    distance = st.slider("Distance From Home (km)", 1, 30, 8)
                    years_at_co = st.slider("Years at Company", 0, 40, 5)
                    job_involvement = st.select_slider("Job Involvement", options=[1, 2, 3, 4], value=3)
                
                submit = st.form_submit_button("LANCER L'ANALYSE")

    with col_viz:
            if submit:
                with st.spinner('XGBoost Intelligence Analysis...'):
                    time.sleep(1)
                    
                    # 1. Initialisation avec model_columns
                    input_df = pd.DataFrame(0, index=[0], columns=model_columns)
                    
                    # 2. Injection des valeurs DIRECTES du formulaire
                    input_df['Age'] = age
                    input_df['MonthlyIncome'] = income
                    input_df['DistanceFromHome'] = distance
                    input_df['YearsAtCompany'] = years_at_co
                    input_df['JobSatisfaction'] = job_sat
                    input_df['EnvironmentSatisfaction'] = env_sat
                    input_df['WorkLifeBalance'] = work_life
                    input_df['StockOptionLevel'] = stock_level
                    input_df['JobInvolvement'] = job_involvement
                    
                    # Gestion de l'OverTime
                    if 'OverTime' in input_df.columns:
                        input_df['OverTime'] = 1 if overtime == "Yes" else 0

                    # 3. Remplissage automatique des colonnes restantes (Neutre)
                    for col in model_columns:
                        if input_df[col].iloc[0] == 0: # 
                            if col in ['RelationshipSatisfaction', 'PerformanceRating', 'Education', 'JobLevel']:
                                input_df[col] = 3
                            elif 'freq_encode' in col:
                                input_df[col] = 0.3

                    # 4. Prédiction
                    dmatrix_input = xgb.DMatrix(input_df)
                    prob = float(model.predict(dmatrix_input)[0])

                

                    # 4. Affichage du graphique (Gauge Chart)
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
                st.info("👈 Entrez les détails à gauche et cliquez sur 'Lancer l'analyse'")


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