import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             roc_auc_score, confusion_matrix, roc_curve, auc)
import xgboost as xgb

warnings.filterwarnings('ignore')
shap.initjs()

# ==============================================================================
# 1. CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(page_title="Heart Disease AI Dashboard", page_icon="❤️", layout="wide")

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main-header {font-size: 2.5rem; font-weight: bold; color: #1f77b4; text-align: center;}
    .sub-header {font-size: 1.2rem; color: #555; text-align: center; margin-bottom: 2rem;}
    .metric-card {background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; text-align: center;}
    .risk-low {background-color: #d4edda; color: #155724; padding: 1rem; border-radius: 0.5rem; font-weight: bold; text-align: center;}
    .risk-moderate {background-color: #fff3cd; color: #856404; padding: 1rem; border-radius: 0.5rem; font-weight: bold; text-align: center;}
    .risk-high {background-color: #f8d7da; color: #721c24; padding: 1rem; border-radius: 0.5rem; font-weight: bold; text-align: center;}
    .risk-very-high {background-color: #721c24; color: #ffffff; padding: 1rem; border-radius: 0.5rem; font-weight: bold; text-align: center;}
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. DATA LOADING & PREPROCESSING
# ==============================================================================
@st.cache_data
def load_data():
    df = pd.read_csv('Heart.csv', na_values=['NA', '?', ''])
    df['AHD'] = df['AHD'].map({"No": 0, "Yes": 1})
    df = df.drop(columns=['HD'], errors='ignore')
    return df

@st.cache_data
def get_preprocessed_data():
    df = load_data()
    num_features = ['Age', 'RestBP', 'Chol', 'MaxHR', 'Oldpeak', 'Ca']
    cat_features = ['Sex', 'ChestPain', 'Fbs', 'RestECG', 'ExAng', 'Slope', 'Thal']
    
    X = df.drop(columns=['AHD'])
    y = df['AHD']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encode', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('cat', categorical_transformer, cat_features)
        ],
        remainder='drop'
    )
    
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X_train_trans, X_test_trans, preprocessor, num_features, cat_features

# ==============================================================================
# 3. MODEL TRAINING & LOADING (Pre-trained Logic)
# ==============================================================================
@st.cache_resource
def get_models():
    model_paths = ['rf_model.pkl', 'xgb_model.pkl', 'preprocessor.pkl']
    
    # If models exist, load them
    if all(os.path.exists(p) for p in model_paths):
        rf_model = joblib.load('rf_model.pkl')
        xgb_model = joblib.load('xgb_model.pkl')
        preprocessor = joblib.load('preprocessor.pkl')
        return rf_model, xgb_model, preprocessor
    
    # Otherwise, train and save them (runs only once)
    with st.spinner("Training and saving models for the first time..."):
        X_train, X_test, y_train, y_test, X_train_trans, X_test_trans, preprocessor, _, _ = get_preprocessed_data()
        
        # Train Random Forest
        rf_model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
        rf_model.fit(X_train_trans, y_train)
        
        # Train XGBoost
        pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, 
                                      scale_pos_weight=pos_weight, random_state=42, n_jobs=-1, eval_metric='logloss')
        xgb_model.fit(X_train_trans, y_train)
        
        # Save models
        joblib.dump(rf_model, 'rf_model.pkl')
        joblib.dump(xgb_model, 'xgb_model.pkl')
        joblib.dump(preprocessor, 'preprocessor.pkl')
        
    return rf_model, xgb_model, preprocessor

# ==============================================================================
# 4. HELPER FUNCTIONS
# ==============================================================================
def get_risk_recommendation(prob):
    if prob <= 0.30:
        return "Low Risk", "risk-low", "Low risk of heart disease. Maintain a healthy lifestyle and routine check-ups."
    elif prob <= 0.50:
        return "Moderate Risk", "risk-moderate", "Moderate risk. Consider lifestyle improvements and consult a physician for preventive advice."
    elif prob <= 0.70:
        return "High Risk", "risk-high", "High risk. Medical consultation and further cardiovascular evaluation are strongly recommended."
    else:
        return "Very High Risk", "risk-very-high", "Very high risk. Immediate medical consultation and comprehensive cardiac evaluation are urgently recommended."

def plot_roc_curve(y_test, y_prob, model_name):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})', color='blue', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve - {model_name}')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    return fig

def plot_feature_importance(model, feature_names, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sns.barplot(x=importances[indices], y=np.array(feature_names)[indices], palette='viridis', ax=ax)
    ax.set_title(title)
    ax.set_xlabel('Importance')
    ax.set_ylabel('Features')
    return fig

# ==============================================================================
# 5. STREAMLIT APP LAYOUT
# ==============================================================================
def main():
    st.markdown('<h1 class="main-header">❤️ Heart Disease Prediction Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced Ensemble Learning & Explainable AI (XAI) for Clinical Decision Support</p>', unsafe_allow_html=True)
    
    # Load data and models
    df = load_data()
    X_train, X_test, y_train, y_test, X_train_trans, X_test_trans, preprocessor, num_features, cat_features = get_preprocessed_data()
    rf_model, xgb_model, preprocessor = get_models()
    feature_names = num_features + cat_features
    
    # Sidebar Navigation (6 Items)
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", [
        "🏠 Home",
        "📊 Data Explorer",
        "📈 Model Performance",
        "🩺 Predict New Patient",
        "🧠 Model Explainability (XAI)",
        "ℹ️ About"
    ])
    
    # -------------------------------------------------------------------------
    # PAGE 1: HOME
    # -------------------------------------------------------------------------
    if page == "🏠 Home":
        st.header("Welcome to the Heart Disease AI Dashboard")
        st.markdown("""
        This dashboard leverages state-of-the-art **Ensemble Machine Learning** models (Random Forest and XGBoost) 
        to predict the likelihood of Atherosclerotic Heart Disease (AHD). 
        
        **Key Features:**
        - 📊 **Data Explorer**: Inspect the underlying clinical dataset.
        - 📈 **Model Performance**: View comprehensive metrics, ROC curves, and feature importance.
        - 🩺 **Predict New Patient**: Input clinical features to get real-time predictions with risk stratification.
        - 🧠 **Explainable AI (XAI)**: Understand *why* the model made a specific prediction using SHAP values.
        """)
        st.info("💡 **Note:** Models are pre-trained and cached for lightning-fast inference.")

    # -------------------------------------------------------------------------
    # PAGE 2: DATA EXPLORER
    # -------------------------------------------------------------------------
    elif page == "📊 Data Explorer":
        st.header("Dataset Overview")
        st.write(f"Total Records: **{df.shape[0]}** | Total Features: **{df.shape[1]}**")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Target Distribution (AHD)")
            fig, ax = plt.subplots(figsize=(5, 5))
            df['AHD'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax, labels=['No Disease (0)', 'Disease (1)'], colors=['#d4edda', '#f8d7da'])
            ax.set_ylabel("")
            st.pyplot(fig)
            
        with col2:
            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)

    # -------------------------------------------------------------------------
    # PAGE 3: MODEL PERFORMANCE
    # -------------------------------------------------------------------------
    elif page == "📈 Model Performance":
        st.header("Model Evaluation Metrics")
        
        # Calculate metrics
        models = {"Random Forest": rf_model, "XGBoost": xgb_model}
        metrics_data = []
        
        for name, model in models.items():
            y_pred = model.predict(X_test_trans)
            y_prob = model.predict_proba(X_test_trans)[:, 1]
            
            metrics_data.append({
                "Model": name,
                "Accuracy": f"{accuracy_score(y_test, y_pred):.4f}",
                "Precision": f"{precision_score(y_test, y_pred):.4f}",
                "Recall": f"{recall_score(y_test, y_pred):.4f}",
                "F1-Score": f"{f1_score(y_test, y_pred):.4f}",
                "ROC-AUC": f"{roc_auc_score(y_test, y_prob):.4f}"
            })
            
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("ROC Curves")
            fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
            for name, model in models.items():
                y_prob = model.predict_proba(X_test_trans)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                roc_auc = auc(fpr, tpr)
                ax_roc.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})', linewidth=2)
            ax_roc.plot([0, 1], [0, 1], 'k--', linewidth=1)
            ax_roc.set_xlabel('False Positive Rate')
            ax_roc.set_ylabel('True Positive Rate')
            ax_roc.legend(loc='lower right')
            ax_roc.grid(alpha=0.3)
            st.pyplot(fig_roc)
            
        with col2:
            st.subheader("Feature Importance (Random Forest)")
            st.pyplot(plot_feature_importance(rf_model, feature_names, "Random Forest Feature Importance"))
            
        st.subheader("Feature Importance (XGBoost)")
        st.pyplot(plot_feature_importance(xgb_model, feature_names, "XGBoost Feature Importance"))

    # -------------------------------------------------------------------------
    # PAGE 4: PREDICT NEW PATIENT
    # -------------------------------------------------------------------------
    elif page == "🩺 Predict New Patient":
        st.header("New Patient Prediction")
        st.markdown("Enter the patient's clinical details below to get a real-time prediction and risk assessment.")
        
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=20, max_value=100, value=55)
            sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
            chest_pain = st.selectbox("Chest Pain Type", ["typical", "nontypical", "nonanginal", "asymptomatic"])
            rest_bp = st.number_input("Resting Blood Pressure (mmHg)", min_value=80, max_value=250, value=130)
            chol = st.number_input("Serum Cholesterol (mg/dL)", min_value=100, max_value=500, value=250)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            rest_ecg = st.selectbox("Resting ECG", [0, 1, 2], format_func=lambda x: ["Normal (0)", "ST-T abnormality (1)", "LV hypertrophy (2)"][x])
            
        with col2:
            max_hr = st.number_input("Max Heart Rate Achieved", min_value=70, max_value=220, value=150)
            ex_ang = st.selectbox("Exercise Induced Angina", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
            slope = st.selectbox("Peak Exercise ST Segment Slope", [1, 2, 3], format_func=lambda x: ["Upsloping (1)", "Flat (2)", "Downsloping (3)"][x-1])
            ca = st.number_input("Number of Major Vessels (0-3)", min_value=0, max_value=3, value=0)
            thal = st.selectbox("Thalassemia", ["normal", "fixed", "reversable"])
            
        model_choice = st.selectbox("Select Prediction Model", ["Random Forest", "XGBoost"])
        
        if st.button("🔮 Predict Risk", type="primary", use_container_width=True):
            # Create DataFrame for prediction
            input_data = pd.DataFrame([{
                'Age': age, 'Sex': sex, 'ChestPain': chest_pain, 'RestBP': rest_bp,
                'Chol': chol, 'Fbs': fbs, 'RestECG': rest_ecg, 'MaxHR': max_hr,
                'ExAng': ex_ang, 'Oldpeak': oldpeak, 'Slope': slope, 'Ca': ca, 'Thal': thal
            }])
            
            # Preprocess
            input_trans = preprocessor.transform(input_data)
            
            # Predict
            model = rf_model if model_choice == "Random Forest" else xgb_model
            prediction = model.predict(input_trans)[0]
            probability = model.predict_proba(input_trans)[0][1]
            
            # Display Results
            st.markdown("---")
            res_col1, res_col2 = st.columns([1, 2])
            
            with res_col1:
                st.subheader("Prediction Result")
                if prediction == 1:
                    st.markdown(f"<h2 style='color:#721c24; text-align:center;'>Positive (Disease)</h2>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<h2 style='color:#155724; text-align:center;'>Negative (No Disease)</h2>", unsafe_allow_html=True)
                st.markdown(f"<h3 style='text-align:center;'>Probability: {probability:.1%}</h3>", unsafe_allow_html=True)
                
            with res_col2:
                risk_level, css_class, recommendation = get_risk_recommendation(probability)
                st.subheader("Clinical Recommendation")
                st.markdown(f"<div class='{css_class}'>⚠️ {risk_level}<br><small>{recommendation}</small></div>", unsafe_allow_html=True)
            
            # Local XAI (SHAP Waterfall)
            st.markdown("---")
            st.subheader(f"🧠 Why did the model make this prediction? (SHAP Explanation)")
            
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_trans)
            
            # Handle SHAP output format safely
            if isinstance(shap_values, list):
                shap_vals_target = shap_values[1]
                base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value
            elif len(shap_values.shape) == 3:
                shap_vals_target = shap_values[:, :, 1]
                base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value
            else:
                shap_vals_target = shap_values
                base_val = explainer.expected_value
                
            explanation = shap.Explanation(
                values=shap_vals_target[0],
                base_values=float(base_val),
                data=input_trans[0],
                feature_names=feature_names
            )
            
            fig_shap, ax = plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(explanation, max_display=10, show=False)
            st.pyplot(fig_shap)

    # -------------------------------------------------------------------------
    # PAGE 5: MODEL EXPLAINABILITY (XAI)
    # -------------------------------------------------------------------------
    elif page == "🧠 Model Explainability (XAI)":
        st.header("Global Model Explainability")
        st.markdown("Understand which features drive the model's predictions across the entire dataset using SHAP Summary Plots.")
        
        xai_model = st.selectbox("Select Model to Explain", ["Random Forest", "XGBoost"])
        model = rf_model if xai_model == "Random Forest" else xgb_model
        
        with st.spinner("Calculating SHAP values (this may take a few seconds)..."):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test_trans)
            
            if isinstance(shap_values, list):
                shap_vals_plot = shap_values[1]
            elif len(shap_values.shape) == 3:
                shap_vals_plot = shap_values[:, :, 1]
            else:
                shap_vals_plot = shap_values
                
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(shap_vals_plot, X_test, feature_names=feature_names, show=False)
            st.pyplot(fig)
            
            st.markdown("""
            **How to read this plot:**
            - **Y-axis**: Features ranked by overall importance.
            - **X-axis**: SHAP value (impact on model output). Positive values push the prediction toward "Disease", negative toward "No Disease".
            - **Color**: Feature value (Red = High, Blue = Low). 
            *Example: High 'Ca' (number of major vessels) in red pushes the prediction strongly toward heart disease.*
            """)

    # -------------------------------------------------------------------------
    # PAGE 6: ABOUT
    # -------------------------------------------------------------------------
    elif page == "ℹ️ About":
        st.header("About This Dashboard")
        st.markdown("""
        This application was built to demonstrate the power of **Ensemble Machine Learning** and **Explainable AI (XAI)** in healthcare.
        
        ### Technologies Used:
        - **Frontend**: Streamlit
        - **Machine Learning**: Scikit-Learn, XGBoost
        - **Explainability**: SHAP (SHapley Additive exPlanations)
        - **Data Processing**: Pandas, NumPy
        
        ### Disclaimer:
        *This dashboard is for educational and demonstrative purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of a qualified healthcare provider with any questions regarding a medical condition.*
        """)

if __name__ == "__main__":
    main()
