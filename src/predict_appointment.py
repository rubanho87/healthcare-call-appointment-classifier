# src/predict_appointment.py

from pathlib import Path
from joblib import load
from .text_cleaning import clean_text  # importe la fonction de nettoyage

# Dossier racine du projet (mini_petit_camion/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Chemins vers les fichiers modèle
VECTORIZER_PATH = BASE_DIR / "models" / "appointment_vectorizer.joblib"
MODEL_PATH      = BASE_DIR / "models" / "appointment_classifier.joblib"

# Chargement du vectorizer et du classifieur entraîné
vectorizer = load(VECTORIZER_PATH)
clf        = load(MODEL_PATH)


def predict_appointment(text: str, threshold: float = 0.5) -> tuple[int, float]:
    """
    Prédit si un appel parle de rendez-vous ("appointment") ou non.

    Parameters
    ----------
    text : str
        Transcription brute de l'appel (texte libre).
    threshold : float, optionnel (par défaut 0.5)
        Seuil de décision entre 0 et 1.
        - proba >= threshold -> label = 1 (rendez-vous)
        - proba <  threshold -> label = 0 (autre)

    Returns
    -------
    label : int
        1 si l'appel est classé comme "appointment", sinon 0.
    proba : float
        Probabilité prédite pour la classe 1 ("appointment").
    """
    # Nettoyage du texte
    cleaned = clean_text(text)

    # Transformation en vecteur bag-of-words
    X = vectorizer.transform([cleaned])

    # Probabilité d'être un "appointment"
    proba = float(clf.predict_proba(X)[0, 1])

    # Application du seuil de décision
    label = int(proba >= threshold)

    return label, proba


if __name__ == "__main__":
    # Petit test interactif dans le terminal
    print("Test du classifieur d'appels (appointment vs autre)")
    print("Saisis une phrase ou un extrait de transcription.\n")

    sample = input("Tape un transcript d'appel :\n> ")

    # Pour des phrases courtes, un seuil plus bas (0.3) est souvent plus pratique
    threshold = 0.3
    label, proba = predict_appointment(sample, threshold=threshold)

    print(f"\nSeuil utilisé       : {threshold}")
    print(f"Pred label_appointment = {label} (proba={proba:.3f})")
