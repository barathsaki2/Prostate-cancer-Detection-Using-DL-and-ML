import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from data_prep import load_data, preprocess_data

def evaluate_model():
    """Loads a saved model and evaluates it on a test dataset."""
    try:
        df = load_data("prostate_test.csv") # Assuming a separate test file
    except FileNotFoundError:
        print("Test file 'prostate_test.csv' not found. Please create one to run evaluation.")
        return

    X_test, y_test = preprocess_data(df)
    
    try:
        model = tf.keras.models.load_model("cnn1d_prostate_model.h5")
    except OSError:
        print("Model file 'cnn1d_prostate_model.h5' not found. Please run train.py first.")
        return

    # Make predictions
    y_pred_prob = model.predict(X_test).ravel()
    y_pred = (y_pred_prob > 0.5).astype(int)

    # Display metrics
    print("\n=== Evaluation Metrics ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # Plot ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='blue', label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='red', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    evaluate_model()
