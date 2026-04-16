"""
train_ml.py -- Skript dlya obucheniya modeli Random Forest.

Algoritm:
  1. Zagruzhaet dataset guitars_dataset.csv
  2. Otdelyayet celevuyu peremennuyu ot priznakov.
  3. Kodiruyet kategorial'nye priznaki cherez OneHotEncoder.
  4. Obuchayet RandomForestClassifier s bazovymi parametrami (dlya borby s shumom).
  5. Otsenivayet Accuracy na testovoj vyborke.
  6. Sokhranyaet ENCODER i OBUCHENNUYU MODEL' v papku models/.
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
    print("  ML MODEL TRAINING -- OBUCHENIE RANDOM FOREST")
    print("=" * 60)

    dataset_path = "guitars_dataset.csv"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Fajl {dataset_path} ne najden. Snachala zapustite synthesizer.py")

    # 1. Zagruzka dannykh
    df = pd.read_csv(dataset_path)
    print(f"[OK] Dannye zagruzheny. Razmer dataseta: {df.shape}")

    # 2. Razdeleniye na fishi i target
    X = df.drop(columns=["guitar_class"])
    y = df["guitar_class"]

    # 3. Train/Test split (80% / 20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. One-Hot Encoding
    # handle_unknown='ignore' neobkhodimo, chtoby ne poluchit' oshibku pri poyavlenii 
    # novykh 'neizvestnykh' znachenij vo vremya prognozirovaniya (inference).
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    
    # Obuchaem engcoder tol'ko na trenirovochnoj vyborke i srazu primenyaem
    X_train_encoded = encoder.fit_transform(X_train)
    X_test_encoded = encoder.transform(X_test)
    print(f"[OK] Kategorialnye priznaki zakodirovany (OHE). Priznakov posle kodirovaniya: {X_train_encoded.shape[1]}")

    # 5. Obuchenie Random Forest
    # Nastrayvваем parametry chtoby ne pereobuchitsja na 5% shuma
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10, 
        min_samples_split=5,
        random_state=42
    )

    rf_model.fit(X_train_encoded, y_train)
    print("[OK] Model RandomForestClassifier obuchena.")

    # 6. Otsenka tochnosti
    y_pred = rf_model.predict(X_test_encoded)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"[OK] Tochnost (Accuracy) na testovoj vyborke: {accuracy:.4f}")

    # 7. Sokhraneniye modeli, encodera i imen priznakov
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    joblib.dump(encoder, os.path.join(models_dir, "encoder.pkl"))
    joblib.dump(rf_model, os.path.join(models_dir, "rf_model.pkl"))
    
    # Sokhranyaem takzhe imena iskhodnykh priznakov dlya pravilnogo formirovaniya df pri predict
    feature_names = list(X.columns)
    joblib.dump(feature_names, os.path.join(models_dir, "feature_names.pkl"))

    print(f"[OK] Artefakty (model, encoder, feature names) sokhraneny v prapku '{models_dir}/'.")
    print("=" * 60)

if __name__ == "__main__":
    main()
