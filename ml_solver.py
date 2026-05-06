import os
import joblib
import pandas as pd

class MLClassifier:
    
    def __init__(self, models_dir="models"):
        encoder_path = os.path.join(models_dir, "encoder.pkl")
        model_path = os.path.join(models_dir, "rf_model.pkl")
        features_path = os.path.join(models_dir, "feature_names.pkl")
        
        if not os.path.exists(model_path) or not os.path.exists(encoder_path) or not os.path.exists(features_path):
            raise FileNotFoundError("Model, encoder ili feature_names ne najdeny. Snachala zapustite train_ml.py")

        self.encoder = joblib.load(encoder_path)
        self.model = joblib.load(model_path)
        self.feature_names = joblib.load(features_path)

    def predict(self, input_properties: dict) -> dict:
        row_data = {}
        for prop in self.feature_names:
            row_data[prop] = [input_properties.get(prop, "N/A")]

        df_input = pd.DataFrame(row_data)
        X_encoded = self.encoder.transform(df_input)

        predicted_class = self.model.predict(X_encoded)[0]
        probabilities = self.model.predict_proba(X_encoded)[0]
        class_classes = list(self.model.classes_)
        class_index = class_classes.index(predicted_class)
        confidence = probabilities[class_index]
        
        all_probs = {
            cls_name: round(prob * 100, 2) 
            for cls_name, prob in zip(class_classes, probabilities)
        }

        return {
            "predicted_class": predicted_class,
            "confidence_percent": round(confidence * 100, 2),
            "all_probabilities": all_probs
        }
