import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif

def load_data(file_path):
    """Loads dataset and performs initial preprocessing."""
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully.")
    return df

def preprocess_data(df, target_col='diagnosis_result', features=['PSA', 'PSA_density', 'Symptom_score']):
    """Encodes target, standardizes features, and reshapes data for CNN1D."""
    
    # Label encoding
    if df[target_col].dtype == 'object':
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])
        print(f"Target column encoded. Classes: {le.classes_}")

    # Feature selection (ANOVA F-score)
    X = df[features].values
    y = df[target_col].values
    selector = SelectKBest(score_func=f_classif, k='all')
    X = selector.fit_transform(X, y)
    print("Feature selection scores:")
    for f, score in zip(features, selector.scores_):
        print(f"  {f}: {score:.4f}")

    # Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Reshape for Conv1D
    X_final = np.expand_dims(X_scaled, axis=1)
    print(f"Data reshaped for CNN1D. Final shape: {X_final.shape}")
    
    return X_final, y

def split_data(X, y):
    """Splits data into training and validation sets."""
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("Data split into training and validation sets.")
    print(f"  Training shape: {X_train.shape}, Validation shape: {X_val.shape}")
    return X_train, X_val, y_train, y_val
