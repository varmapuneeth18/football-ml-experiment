import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
import xgboost as xgb
import json
import os

DATA_PATH = "data/"

def load_data():
    files = [f for f in os.listdir(DATA_PATH) if f.endswith(".csv")]
    df = pd.read_csv(os.path.join(DATA_PATH, files[0]))
    print(f"Loaded {len(df)} matches, columns: {list(df.columns)}")
    return df

def encode_teams(df):
    le = LabelEncoder()
    all_teams = pd.concat([df["home_team"], df["away_team"]])
    le.fit(all_teams)
    df = df.copy()
    df["home_team_enc"] = le.transform(df["home_team"])
    df["away_team_enc"] = le.transform(df["away_team"])
    return df, le

def encode_target(df):
    le = LabelEncoder()
    df = df.copy()
    df["outcome_enc"] = le.fit_transform(df["match_outcome"])
    return df, le

def run_experiment_1(df):
    """Logistic Regression on team identities only."""
    print("\n=== Experiment 1: Logistic Regression — Team Identities ===")
    df, team_le = encode_teams(df)
    df, outcome_le = encode_target(df)

    X = df[["home_team_enc", "away_team_enc"]]
    y = df["outcome_enc"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (macro): {f1:.4f}")
    print(classification_report(y_test, preds, target_names=outcome_le.classes_))
    return {"experiment": 1, "accuracy": acc, "f1_macro": f1}

def run_experiment_2(df):
    """Logistic Regression with half-time scores added."""
    print("\n=== Experiment 2: Logistic Regression — Team Identities + HT Score ===")
    df, team_le = encode_teams(df)
    df, outcome_le = encode_target(df)

    X = df[["home_team_enc", "away_team_enc", "halftime_home", "halftime_away"]]
    y = df["outcome_enc"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (macro): {f1:.4f}")
    print(classification_report(y_test, preds, target_names=outcome_le.classes_))
    return {"experiment": 2, "accuracy": acc, "f1_macro": f1}

def run_experiment_3(df):
    """XGBoost with all features."""
    print("\n=== Experiment 3: XGBoost — All Features ===")
    df, team_le = encode_teams(df)
    df, outcome_le = encode_target(df)

    comp_le = LabelEncoder()
    df["competition_enc"] = comp_le.fit_transform(df["competition_name"])

    X = df[["home_team_enc", "away_team_enc", "halftime_home", "halftime_away", "competition_enc"]]
    y = df["outcome_enc"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                               use_label_encoder=False, eval_metric="mlogloss", random_state=42)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (macro): {f1:.4f}")
    print(classification_report(y_test, preds, target_names=outcome_le.classes_))
    return {"experiment": 3, "accuracy": acc, "f1_macro": f1}

if __name__ == "__main__":
    df = load_data()

    results = []
    results.append(run_experiment_1(df))
    results.append(run_experiment_2(df))
    results.append(run_experiment_3(df))

    print("\n=== Summary ===")
    for r in results:
        print(f"Experiment {r['experiment']}: Accuracy={r['accuracy']:.4f}, F1={r['f1_macro']:.4f}")

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to results.json")
