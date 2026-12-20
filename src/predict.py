import re
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "product_category_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.joblib"


def basic_clean(text: str) -> str:
    """Same cleaning as in training."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_artifacts(
    vectorizer_path: Path = VECTORIZER_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
):
    """Load the saved TF-IDF vectorizer, model, and metadata."""
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Missing vectorizer file: {vectorizer_path}\n"

        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing model file: {model_path}\n"

        )

    vectorizer = joblib.load(vectorizer_path)
    model = joblib.load(model_path)

    metadata = joblib.load(metadata_path) if metadata_path.exists() else None
    return vectorizer, model, metadata


def predict_category(text: str, vectorizer, model) -> str:
   
    cleaned = basic_clean(text)
    text_tfidf = vectorizer.transform([cleaned])
    prediction = model.predict(text_tfidf)[0]
    return prediction


def predict_categories(texts: list[str], vectorizer, model) -> list[str]:
   
    cleaned_texts = [basic_clean(text) for text in texts]
    text_tfidf = vectorizer.transform(cleaned_texts)
    predictions = model.predict(text_tfidf)
    return predictions.tolist()
