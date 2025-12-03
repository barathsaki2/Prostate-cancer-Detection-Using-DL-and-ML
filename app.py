# =============================================================
# Streamlit App for Prostate Cancer CNN1D (Final Version)
# =============================================================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc

# --- 1. Configuration and Model/Data Constants ---
st.set_page_config(page_title="Prostate Cancer CNN1D", layout="wide")
st.title("Prostate Cancer CNN1D Prediction & Analysis")

# Hardcoded scaler parameters derived from a training dataset (prostate.csv analysis)
SCALER_PARAMS = {
    'Age': {'mean': 63.3005, 'std': 8.0163},
    'Prostate_volume': {'mean': 42.2476, 'std': 16.9238},
    'PSA': {'mean': 6.15598, 'std': 4.84649},
    'PSA_density': {'mean': 0.23122, 'std': 0.20822},
    'Symptom_score': {'mean': 4.18439, 'std': 2.14801},
}
# Features actually used by the CNN1D model (input shape must match this count)
MODEL_FEATURES = ['PSA', 'PSA_density', 'Symptom_score'] 
TARGET_COL = 'diagnosis_result'

# Try importing TensorFlow safely
try:
    import tensorflow as tf
except Exception as e:
    st.error(
        "❌ TensorFlow failed to import. Check your installation/environment."
        f"Error details: {e}"
    )
    st.stop()

# Load the CNN model once
@st.cache_resource
def load_cnn_model():
    """Loads the pre-trained Keras model and caches it."""
    try:
        model = tf.keras.models.load_model("cnn1d_prostate_model.h5")
        return model
    except Exception as e:
        # Secondary attempt: Try loading with 'compile=False' for version compatibility
        try:
            model = tf.keras.models.load_model("cnn1d_prostate_model.h5", compile=False)
            return model
        except Exception as e_final:
            st.error(f"Failed to load the model 'cnn1d_prostate_model.h5'. Ensure file is present and TensorFlow versions match. Error: {e_final}")
            st.stop()

model = load_cnn_model()
st.sidebar.success("✅ Model loaded successfully.")


# --- 2. Helper Functions ---
def preprocess_and_predict(X_raw, scaler_params, features_used):
    """Scales raw input data and makes a prediction using the CNN model."""
    
    # 1. Select and prepare only the features the model was trained on
    X_df = pd.DataFrame(X_raw, columns=features_used)
    X_processed = X_df.values # numpy array (samples, 3)

    # 2. Apply standard scaling using hardcoded parameters
    X_scaled = np.zeros_like(X_processed, dtype=float)
    for i, feature in enumerate(features_used):
        mu = scaler_params[feature]['mean']
        sigma = scaler_params[feature]['std']
        # Apply Z-score standardization: (x - mu) / sigma
        X_scaled[:, i] = (X_processed[:, i] - mu) / sigma

    # 3. Reshape for Conv1D: (samples, timesteps=1, features)
    X_final = np.expand_dims(X_scaled, axis=1)

    # 4. Predict
    y_pred_prob = model.predict(X_final, verbose=0).ravel()
    y_pred = (y_pred_prob > 0.5).astype(int)

    return y_pred, y_pred_prob

def display_plotly_metrics(y_true, y_pred, y_pred_prob):
    """Displays evaluation metrics, Confusion Matrix, and ROC Curve using Plotly."""
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    cr = classification_report(y_true, y_pred, output_dict=True)
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    st.write(f"**Accuracy:** {acc:.4f}")
    st.write(f"**ROC AUC:** {roc_auc:.4f}")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Interactive Confusion Matrix:**")
        # Plotly for Confusion Matrix
        cm_df = pd.DataFrame(cm, index=['Actual 0 (Benign)', 'Actual 1 (Malignant)'], 
                             columns=['Pred 0 (Benign)', 'Pred 1 (Malignant)'])
        fig_cm = px.imshow(cm_df, text_auto=True, aspect="auto", 
                           color_continuous_scale='Blues', 
                           title="Confusion Matrix")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.write("**Interactive ROC Curve:**")
        # Plotly for ROC Curve
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f'ROC curve (AUC = {roc_auc:.2f})', 
                                    mode='lines', line=dict(color='blue')))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name='Random Guess', 
                                    mode='lines', line=dict(dash='dash', color='red')))
        fig_roc.update_layout(title='ROC Curve', xaxis_title='False Positive Rate', 
                              yaxis_title='True Positive Rate', yaxis=dict(scaleanchor="x", scaleratio=1))
        st.plotly_chart(fig_roc, use_container_width=True)

    st.write("**Classification Report:**")
    st.dataframe(pd.DataFrame(cr).transpose())


# =========================================================
# --- 3. Single Patient Prediction (Sidebar) ---
# =========================================================
st.sidebar.header("Single Patient Prediction")
st.sidebar.info(f"Model uses only: {', '.join(MODEL_FEATURES)}")

with st.sidebar.form("single_prediction_form"):
    st.subheader("Input Features")
    
    # User-requested inputs (all 5 features)
    age_input = st.number_input("Age (years)", min_value=18, max_value=100, value=65, step=1)
    volume_input = st.number_input("Prostate Volume (cm³)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
    
    psa_input = st.number_input("PSA (ng/ml)", min_value=-5.0, max_value=25.0, value=6.0, step=0.1)
    density_input = st.number_input("PSA Density", min_value=-1.0, max_value=2.0, value=0.2, step=0.01, format="%.2f")
    score_input = st.number_input("Symptom Score (0-10)", min_value=0.0, max_value=10.0, value=4.0, step=0.1)
    
    predict_button = st.form_submit_button("Get Prediction")

if predict_button:
    # 1. Prepare raw input array (only the 3 features used by the model)
    single_X_raw = np.array([[psa_input, density_input, score_input]])

    # 2. Preprocess and Predict
    single_y_pred, single_y_pred_prob = preprocess_and_predict(single_X_raw, SCALER_PARAMS, MODEL_FEATURES)
    
    # 3. Display Result
    prediction_label = "Malignant (Cancer)" if single_y_pred[0] == 1 else "Benign (No Cancer)"
    prob_percent = single_y_pred_prob[0] * 100

    st.sidebar.markdown("---")
    st.sidebar.subheader("Prediction Result")
    
    if single_y_pred[0] == 1:
        st.sidebar.error(f"**Result: {prediction_label}**")
    else:
        st.sidebar.success(f"**Result: {prediction_label}**")
        
    st.sidebar.write(f"Confidence (Malignant): **{prob_percent:.2f}%**")

st.sidebar.markdown("---")


# =========================================================
# --- 4. Batch Prediction (Main Panel) ---
# =========================================================
st.header("Batch Prediction (CSV Upload)")
uploaded_file = st.file_uploader("Upload CSV Test Data", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Test Dataset (Batch Prediction)")
    st.dataframe(df.head())

    # --- Encode target if needed ---
    if TARGET_COL in df.columns:
        if df[TARGET_COL].dtype == 'object':
            le = LabelEncoder()
            df['target_encoded'] = le.fit_transform(df[TARGET_COL])
            st.write(f"Label Encoding: {le.classes_[0]} → 0 (Benign), {le.classes_[1]} → 1 (Malignant)")
        else:
            df['target_encoded'] = df[TARGET_COL]

        y_true = df['target_encoded'].values
        
        # --- Exploratory Data Analysis (EDA) ---
        st.subheader("Exploratory Data Analysis (EDA) & Correlation")
        
        # Missing values
        st.write("**Missing Values:**")
        st.dataframe(df.isnull().sum().rename('Missing Values').to_frame().T)

        col_dist, col_corr = st.columns(2)
        
        with col_dist:
            st.write("**Interactive Target Distribution:**")
            # Plotly Countplot
            target_counts = df['target_encoded'].value_counts().reset_index()
            target_counts.columns = ['Diagnosis', 'Count']
            fig_target = px.bar(target_counts, x='Diagnosis', y='Count', 
                                color='Diagnosis', title='Target Distribution', 
                                labels={'Diagnosis': '0: Benign, 1: Malignant'})
            st.plotly_chart(fig_target, use_container_width=True)

        with col_corr:
            st.write("**Interactive Feature Distributions:**")
            # Plotly Histograms for the 3 main features
            fig_hist = go.Figure()
            for i, feature in enumerate(MODEL_FEATURES):
                fig_hist.add_trace(go.Histogram(x=df[feature], name=feature, opacity=0.7))
            fig_hist.update_layout(barmode='overlay', title='Feature Distributions', 
                                   xaxis_title='Value', yaxis_title='Count')
            st.plotly_chart(fig_hist, use_container_width=True)
            
        # Correlation Heatmap
        st.write("**Interactive Correlation Heatmap:**")
        numeric_df = df.select_dtypes(include=np.number).drop(columns=['id'], errors='ignore')
        corr_matrix = numeric_df.corr()
        fig_corr = px.imshow(corr_matrix, text_auto=True, aspect="auto", 
                             color_continuous_scale='RdBu_r', 
                             title="Correlation Heatmap (All Numeric Columns)")
        st.plotly_chart(fig_corr, use_container_width=True)


        # --- Prediction & Evaluation ---
        st.subheader("Prediction & Evaluation")
        
        # Prepare raw data (only the features used by the model)
        X_raw = df[MODEL_FEATURES].values

        # Preprocess and Predict using consistent scaling
        y_pred, y_pred_prob = preprocess_and_predict(X_raw, SCALER_PARAMS, MODEL_FEATURES)

        # --- Display Results ---
        df_results = df.copy()
        df_results['Predicted'] = y_pred
        df_results['Pred_Prob'] = y_pred_prob
        df_results['Actual_Encoded'] = y_true
        
        st.write("**Actual vs Predicted (first 10 rows):**")
        st.dataframe(df_results[['Actual_Encoded', 'Predicted', 'Pred_Prob'] + MODEL_FEATURES].head(10))

        # --- Evaluation Metrics ---
        st.subheader("Evaluation Metrics")
        display_plotly_metrics(y_true, y_pred, y_pred_prob)

        st.success("Batch prediction and evaluation completed successfully!")
    else:
        st.error(f"The uploaded CSV must contain the following features: {MODEL_FEATURES} and the target column '{TARGET_COL}' for evaluation.")

else:
    st.info("Please use the file uploader above for Batch Prediction or the sidebar for a Single Patient Prediction.")

