# Comment Safety Analytics

A student project that analyses comments for potential toxicity. The first version uses a TF-IDF + Logistic Regression classifier trained on the Jigsaw Toxic Comment Classification dataset. It supports one-comment predictions and CSV batch predictions.

## 1. Put the dataset in place
Copy the original Jigsaw `train.csv` file into this folder, beside `app.py` and `train_model.py`. Keep the original file unchanged.

Expected columns include `comment_text` and `toxic`. The full Jigsaw file also contains `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`.

## 2. Set up Python (Windows / VS Code)
Open this folder in VS Code and open a terminal.

Create a virtual environment:
```powershell
py -m venv .venv
```

If PowerShell blocks activation, use:
```powershell
cmd /k .venv\Scripts\activate.bat
```

Install packages:
```cmd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. Check the dataset
```cmd
python check_dataset.py
```

## 4. Train and evaluate the model
```cmd
python train_model.py
```
This saves `models/toxicity_model.pkl`. Training may take several minutes.

## 5. Run the web app
```cmd
python app.py
```
Open the local address printed in the terminal (usually http://127.0.0.1:5000).

## CSV batch analysis
Upload a CSV with a text column named one of: `comment_text`, `text`, `comment`, `comments`, `message`, `content`, `post`, or `tweet`. The app returns a CSV with `toxicity_score_percent` and `predicted_label` columns added.

## Important limitations
- A model score is an estimate, not a probability guaranteed to be calibrated.
- This model only predicts the dataset's binary `toxic` label; it does not independently diagnose bullying, intent, or context.
- The training data reflects its source and may contain bias. Review flagged comments before taking moderation action.
- Do not upload private or sensitive comments without appropriate permission.
