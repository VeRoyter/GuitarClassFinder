"""
train_ml.py -- Скрипт для обучения модели Random Forest.

Алгоритм:
  1. Загружает датасет guitars_dataset.csv
  2. Отделяет целевую переменную от признаков.
  3. Кодирует категориальные признаки через OneHotEncoder.
  4. Обучает RandomForestClassifier с базовыми параметрами (для борьбы с шумом).
  5. Оценивает Accuracy на тестовой выборке.
  6. Сохраняет ENCODER и ОБУЧЕННУЮ МОДЕЛЬ в папку models/.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

def main():
    print("=" * 60)
    print("  ML MODEL TRAINING -- ОБУЧЕНИЕ RANDOM FOREST")
    print("=" * 60)

    dataset_path = "guitars_dataset.csv"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Файл {dataset_path} не найден. Сначала запустите synthesizer.py")

    # 1. Загрузка данных
    df = pd.read_csv(dataset_path)
    print(f"[OK] Данные загружены. Размер датасета: {df.shape}")

    # 2. Разделение на фичи и таргет
    X = df.drop(columns=["guitar_class"])
    y = df["guitar_class"]

    # 3. Train/Test split (80% / 20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. One-Hot Encoding
    # handle_unknown='ignore' необходимо, чтобы не получить ошибку при появлении 
    # новых 'неизвестных' значений во время прогнозирования (inference).
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    
    # Обучаем энкодер только на тренировочной выборке и сразу применяем
    X_train_encoded = encoder.fit_transform(X_train)
    X_test_encoded = encoder.transform(X_test)
    print(f"[OK] Категориальные признаки закодированы (OHE). Признаков после кодирования: {X_train_encoded.shape[1]}")

    # 5. Обучение Random Forest
    # Настраиваем параметры чтобы не переобучиться на 5% шума
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10, 
        min_samples_split=5,
        random_state=42
    )

    rf_model.fit(X_train_encoded, y_train)
    print("[OK] Модель RandomForestClassifier обучена.")

    # 6. Оценка точности
    y_pred = rf_model.predict(X_test_encoded)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"[OK] Точность (Accuracy) на тестовой выборке: {accuracy:.4f}")

    # 7. Сохранение модели, энкодера и имен признаков
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    joblib.dump(encoder, os.path.join(models_dir, "encoder.pkl"))
    joblib.dump(rf_model, os.path.join(models_dir, "rf_model.pkl"))
    
    # Сохраняем также имена исходных признаков для правильного формирования df при predict
    feature_names = list(X.columns)
    joblib.dump(feature_names, os.path.join(models_dir, "feature_names.pkl"))

    print(f"[OK] Артефакты (model, encoder, feature names) сохранены в папку '{models_dir}/'.")
    print("=" * 60)

if __name__ == "__main__":
    main()