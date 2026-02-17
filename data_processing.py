"""
data_processing.py — Cardio dataset tayyorlash moduli
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

CSV_PATH = 'cardio_train.csv'

FEATURE_COLUMNS = [
    'age_years', 'gender', 'height', 'weight', 'bmi',
    'ap_hi', 'ap_lo', 'cholesterol', 'gluc',
    'smoke', 'alco', 'active'
]
TARGET_COLUMN = 'cardio'


def load_and_prepare(filepath: str = CSV_PATH):
    """CSV dan o'qib, tozalab, train/test ajratib qaytaradi."""
    df = pd.read_csv(filepath, sep=';')

    # Yoshni kundan yilga o'tkazish
    df['age_years'] = (df['age'] / 365).astype(int)

    # BMI hisoblash
    df['bmi'] = (df['weight'] / ((df['height'] / 100) ** 2)).round(1)

    # Noto'g'ri qiymatlarni filtrlash
    df = df[
        (df['ap_hi'] >= 60)  & (df['ap_hi'] <= 250) &
        (df['ap_lo'] >= 40)  & (df['ap_lo'] <= 180) &
        (df['height'] >= 100) & (df['height'] <= 220) &
        (df['weight'] >= 30)  & (df['weight'] <= 200) &
        (df['age_years'] >= 1) & (df['age_years'] <= 150)
    ].copy()

    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    return df, X_train, X_test, y_train, y_test, scaler, FEATURE_COLUMNS


def prepare_single_input(user_input: dict, scaler: StandardScaler) -> np.ndarray:
    """Foydalanuvchi kiritmasini model uchun tayyorlaydi."""
    # BMI avtomatik hisoblash
    h = user_input.get('height', 170)
    w = user_input.get('weight', 70)
    user_input['bmi'] = round(w / ((h / 100) ** 2), 1)

    row = [float(user_input.get(f, 0)) for f in FEATURE_COLUMNS]
    arr = np.array(row).reshape(1, -1)
    return scaler.transform(arr)
