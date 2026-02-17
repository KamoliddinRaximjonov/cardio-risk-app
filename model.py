"""
model.py — ML modellar moduli (Random Forest asosiy)
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix,
    roc_curve, classification_report
)
import warnings
warnings.filterwarnings('ignore')

MODEL_PATH = 'cardio_model.pkl'
SCALER_PATH = 'cardio_scaler.pkl'


def train_model(X_train, y_train, random_state=42):
    """Random Forest modelini o'qitadi."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Model samaradorligini baholaydi."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)

    return {
        'accuracy':    round(accuracy_score(y_test, y_pred), 4),
        'roc_auc':     round(roc_auc_score(y_test, y_proba), 4),
        'conf_matrix': confusion_matrix(y_test, y_pred),
        'fpr': fpr,
        'tpr': tpr,
        'report': classification_report(y_test, y_pred, output_dict=True)
    }


def predict_single(model, X_input: np.ndarray) -> dict:
    """Bitta kuzatuv uchun bashorat."""
    prediction  = int(model.predict(X_input)[0])
    probability = float(model.predict_proba(X_input)[0][1]) * 100

    if probability < 30:
        risk_level = "🟢 Past xavf"
        color      = "green"
    elif probability < 60:
        risk_level = "🟡 O'rta xavf"
        color      = "orange"
    else:
        risk_level = "🔴 Yuqori xavf"
        color      = "red"

    return {
        'prediction':  prediction,
        'probability': round(probability, 1),
        'risk_level':  risk_level,
        'color':       color,
    }


def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """Feature ahamiyatini qaytaradi."""
    return pd.DataFrame({
        'feature':    feature_names,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False).reset_index(drop=True)


def save_artifacts(model, scaler):
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)


def load_artifacts():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler
