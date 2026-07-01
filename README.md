# Football Match Outcome Prediction

Predicting football match outcomes (Home Win / Draw / Away Win) using the 2024-25 Top 5 European Leagues + UCL dataset.

## Experiments

| # | Model | Features | Accuracy |
|---|-------|----------|----------|
| 1 | Logistic Regression | Team identities | _pending_ |
| 2 | Logistic Regression | Teams + HT score | _pending_ |
| 3 | XGBoost | Teams + HT score + Competition | _pending_ |

Full experiment log: [EXPERIMENTS.md](EXPERIMENTS.md)

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Kaggle credentials
Edit `setup.sh` with your Kaggle username and API key, then run:
```bash
bash setup.sh
```

### 3. Run locally
```bash
python train.py
```

### 4. Run on SageMaker

**First, create a SageMaker IAM role:**
1. Go to AWS IAM → Roles → Create Role
2. Choose "SageMaker" as the trusted entity
3. Attach policy: `AmazonSageMakerFullAccess`
4. Copy the Role ARN

**Then configure and launch:**
```bash
# Edit launch_sagemaker.py with your REGION, ROLE_ARN, BUCKET
python launch_sagemaker.py
```

## Dataset

[Football Matches 2024-25 — Top 5 Leagues](https://www.kaggle.com/datasets/tarekmasryo/football-matches-20242025-top-5-leagues)  
1,941 matches · Full-time & half-time scores · Derived features
