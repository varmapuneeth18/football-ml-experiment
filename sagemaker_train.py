"""
SageMaker training entry point.
Upload this file to S3 and use it as the entry point for a SageMaker SKLearn/XGBoost job.
"""
import argparse
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import xgboost as xgb
import joblib
import json

def load_data(data_dir):
    files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
    return pd.read_csv(os.path.join(data_dir, files[0]))

def encode(df):
    df = df.copy()
    team_le = LabelEncoder()
    all_teams = pd.concat([df["home_team"], df["away_team"]])
    team_le.fit(all_teams)
    df["home_team_enc"] = team_le.transform(df["home_team"])
    df["away_team_enc"] = team_le.transform(df["away_team"])

    comp_le = LabelEncoder()
    df["competition_enc"] = comp_le.fit_transform(df["competition_name"])

    outcome_le = LabelEncoder()
    df["outcome_enc"] = outcome_le.fit_transform(df["match_outcome"])
    return df, outcome_le

def train(args):
    df = load_data(args.train)
    df, outcome_le = encode(df)

    feature_sets = {
        "exp1_teams_only": ["home_team_enc", "away_team_enc"],
        "exp2_with_ht": ["home_team_enc", "away_team_enc", "halftime_home", "halftime_away"],
        "exp3_xgboost": ["home_team_enc", "away_team_enc", "halftime_home", "halftime_away", "competition_enc"],
    }

    y = df["outcome_enc"]
    results = {}

    for name, features in feature_sets.items():
        X = df[features]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if name == "exp3_xgboost":
            model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                       use_label_encoder=False, eval_metric="mlogloss", random_state=42)
        else:
            model = LogisticRegression(max_iter=1000)

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        results[name] = {"accuracy": acc, "f1_macro": f1}
        print(f"[{name}] Accuracy: {acc:.4f} | F1: {f1:.4f}")

        joblib.dump(model, os.path.join(args.model_dir, f"{name}.pkl"))

    with open(os.path.join(args.model_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    args = parser.parse_args()
    train(args)
