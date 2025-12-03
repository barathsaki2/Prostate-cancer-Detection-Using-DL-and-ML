# =============================
# Prostate Cancer CNN1D Pipeline with Step-by-Step Display
# =============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input
from tensorflow.keras.optimizers import Adam
from keras_tuner import HyperModel, RandomSearch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc

# ----------------------------
# Load dataset
# ----------------------------
df = pd.read_csv("prostate.csv")
print("=== Initial Dataset ===")
print(df.head())
print(df.info())
print(df.describe())
print("Missing values:\n", df.isnull().sum())

# ----------------------------
# Label encoding (if needed)
# ----------------------------
target_col = 'diagnosis_result'  # Updated target column
if df[target_col].dtype == 'object':
    print("\n=== Label Encoding Target Column ===")
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col])
    print("Classes:", le.classes_)
    print(df[target_col].head())

# ----------------------------
# Feature selection (ANOVA F-score)
# ----------------------------
features = ['PSA', 'PSA_density', 'Symptom_score']  # update as needed
X = df[features].values
y = df[target_col].values

print("\n=== Feature Selection: Before ===")
print(pd.DataFrame(X, columns=features).head())

selector = SelectKBest(score_func=f_classif, k='all')
X_new = selector.fit_transform(X, y)

print("\nFeature scores:")
for f, score in zip(features, selector.scores_):
    print(f"{f}: {score:.4f}")

print("\n=== Feature Selection: After ===")
print(pd.DataFrame(X_new, columns=features).head())

# ----------------------------
# Standardization
# ----------------------------
print("\n=== Standardization: Before ===")
print(pd.DataFrame(X_new, columns=features).head(5))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_new)

print("\n=== Standardization: After ===")
print(pd.DataFrame(X_scaled, columns=features).head(5))

# ----------------------------
# Reshape for Conv1D
# ----------------------------
X_final = np.expand_dims(X_scaled, axis=1)  # shape: (samples, 1, features)
print("\n=== Shape for Conv1D ===")
print("X shape:", X_final.shape)

# ----------------------------
# Train-test split
# ----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X_final, y, test_size=0.2, random_state=42, stratify=y
)
print("\n=== Train/Test Split ===")
print("X_train shape:", X_train.shape)
print("X_val shape:", X_val.shape)
print("y_train distribution:", np.bincount(y_train))
print("y_val distribution:", np.bincount(y_val))

# ----------------------------
# CNN1D Hypermodel
# ----------------------------
class ProstateHyperModel(HyperModel):
    def build(self, hp):
        model = Sequential()
        model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))
        
        conv1_filters = hp.Int('conv1_filters', 16, 128, step=16)
        conv1_kernel = hp.Int('conv1_kernel', 1, X_train.shape[2], step=1)
        model.add(Conv1D(filters=conv1_filters, kernel_size=conv1_kernel, activation='relu', padding='valid'))
        model.add(Dropout(hp.Float('dropout1', 0.1, 0.5, step=0.1)))
        
        model.add(Flatten())
        dense_units = hp.Int('dense_units', 16, 128, step=16)
        model.add(Dense(dense_units, activation='relu'))
        model.add(Dropout(hp.Float('dropout2', 0.1, 0.5, step=0.1)))
        
        model.add(Dense(1, activation='sigmoid'))
        
        learning_rate = hp.Float('learning_rate', 1e-4, 1e-2, sampling='log')
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        return model

# ----------------------------
# Hyperparameter tuning
# ----------------------------
tuner = RandomSearch(
    ProstateHyperModel(),
    objective='val_auc',
    max_trials=3,  # reduce for demo, increase later
    executions_per_trial=1,
    overwrite=True,
    directory='prostate_tuner',
    project_name='cnn1d_prostate'
)

tuner.search(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=16)

# ----------------------------
# Best model
# ----------------------------
best_model = tuner.get_best_models(num_models=1)[0]
print("\n=== Best Model Summary ===")
best_model.summary()

best_model.save("cnn1d_prostate_model.h5")

# ----------------------------
# Evaluation
# ----------------------------
y_pred_prob = best_model.predict(X_val).ravel()
y_pred = (y_pred_prob > 0.5).astype(int)

print("\n=== Evaluation Metrics ===")
print("Accuracy:", accuracy_score(y_val, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))
print("Classification Report:\n", classification_report(y_val, y_pred))

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_val, y_pred_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, color='blue', label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0,1], [0,1], color='red', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()

# =============================
# End of Pipeline
# =============================
