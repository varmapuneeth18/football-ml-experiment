#!/bin/bash
# Run this once to set up your environment

pip install kaggle scikit-learn xgboost pandas matplotlib seaborn boto3 sagemaker

# Set up Kaggle credentials
mkdir -p ~/.kaggle
cat > ~/.kaggle/kaggle.json << EOF
{"username":"YOUR_KAGGLE_USERNAME","key":"YOUR_KAGGLE_KEY"}
EOF
chmod 600 ~/.kaggle/kaggle.json

# Download dataset
kaggle datasets download -d tarekmasryo/football-matches-20242025-top-5-leagues --unzip -p data/
