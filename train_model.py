from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "train_small.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "toxicity_model.pkl"

def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Place the Jigsaw train.csv file beside train_model.py."
        )

    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH, usecols=["comment_text", "toxic"])
    df = df.dropna(subset=["comment_text", "toxic"])
    df["comment_text"] = df["comment_text"].astype(str).str.strip()
    df = df[df["comment_text"] != ""]
    df["toxic"] = df["toxic"].astype(int)

    X, y = df["comment_text"], df["toxic"]
    print(f"Total comments: {len(df):,}")
    print(f"Non-toxic: {(y == 0).sum():,} | Toxic: {(y == 1).sum():,}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            strip_accents="unicode", lowercase=True, ngram_range=(1, 2),
            max_features=150_000, min_df=2, sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )),
    ])

    print("\nTraining model; this can take several minutes...")
    model.fit(X_train, y_train)

    print("\n--- HELD-OUT TEST RESULTS ---")
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    print(classification_report(
        y_test, predictions, target_names=["Non-toxic", "Toxic"], digits=3
    ))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, predictions))
    print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.3f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")
    print("Done! You can now run: python app.py")

if __name__ == "__main__":
    main()
