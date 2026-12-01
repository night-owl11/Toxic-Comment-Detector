from pathlib import Path
import io
import joblib
import pandas as pd
from flask import Flask, render_template, request, send_file

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "toxicity_model.pkl"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit

def get_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET"])
def index():
    model_ready = MODEL_PATH.exists()
    return render_template("index.html", model_ready=model_ready)

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("comment", "").strip()
    if not text:
        return render_template("index.html", model_ready=MODEL_PATH.exists(),
                               error="Please enter a comment.", comment=text)
    model = get_model()
    if model is None:
        return render_template("index.html", model_ready=False,
                               error="The model has not been trained yet. Run python train_model.py first.",
                               comment=text)
    probability = float(model.predict_proba([text])[0][1]) * 100
    label = "Potentially toxic" if probability >= 80 else "Likely non-toxic"
    return render_template("index.html", model_ready=True, comment=text,
                           prediction=label, score=round(probability, 1))

@app.route("/predict_csv", methods=["POST"])
def predict_csv():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return render_template("index.html", model_ready=MODEL_PATH.exists(),
                               error="Choose a CSV file first.")
    if not uploaded.filename.lower().endswith(".csv"):
        return render_template("index.html", model_ready=MODEL_PATH.exists(),
                               error="Please upload a .csv file.")
    model = get_model()
    if model is None:
        return render_template("index.html", model_ready=False,
                               error="The model has not been trained yet. Run python train_model.py first.")
    try:
        df = pd.read_csv(uploaded)
        candidates = ["comment_text", "text", "comment", "comments", "message", "content", "post", "tweet"]
        text_column = next((c for c in candidates if c in df.columns), None)
        if text_column is None:
            return render_template("index.html", model_ready=True,
                                   error="No comment-text column found. Use a column named comment_text, text, comment, message, or content.")
        texts = df[text_column].fillna("").astype(str)
        df["toxicity_score_percent"] = (model.predict_proba(texts)[:, 1] * 100).round(1)
        df["predicted_label"] = df["toxicity_score_percent"].apply(
            lambda value: "Potentially toxic" if value >= 50 else "Likely non-toxic"
        )
        output = io.BytesIO()
        df.to_csv(output, index=False)
        output.seek(0)
        return send_file(output, mimetype="text/csv", as_attachment=True,
                         download_name="comment_safety_results.csv")
    except Exception as exc:
        return render_template("index.html", model_ready=True,
                               error=f"Could not process the CSV: {exc}")

if __name__ == "__main__":
    app.run(debug=True)
