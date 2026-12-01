"""Pipeline ML pour la prédiction du churn client (Churn_Modelling.csv)."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["Surname", "Geography", "RowNumber", "CustomerId"]


def prepare_data(data_filename="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV, le nettoie et le sépare en train/test.

    Returns:
        tuple: x_train, x_test, y_train, y_test
    """
    df = pd.read_csv(data_filename)

    if TARGET not in df.columns:
        raise ValueError(f"La colonne cible '{TARGET}' est absente du fichier.")

    df = df.drop_duplicates().dropna()
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")

    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et le retourne."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle : accuracy, rapport et matrice de confusion."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy score : {accuracy * 100:.2f}%")
    print("\nClassification report :")
    print(classification_report(y_test, y_pred))
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))

    return accuracy


def save_model(model, filename="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, filename)
    print(f"Modèle sauvegardé dans {filename}")


def load_model(filename="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(filename)
    print(f"Modèle chargé depuis {filename}")
    return model
