"""
Run this locally to kick off a SageMaker training job.
Prerequisites:
  - AWS CLI configured (aws configure)
  - SageMaker execution role created (see README)
  - Dataset uploaded to S3
"""
import boto3
import sagemaker
from sagemaker.sklearn.estimator import SKLearn

# --- CONFIG ---
REGION = "us-east-1"          # change to your region
ROLE_ARN = "YOUR_SAGEMAKER_ROLE_ARN"   # paste IAM role ARN here
BUCKET = "YOUR_S3_BUCKET"     # your S3 bucket name
S3_DATA_PREFIX = "football-ml/data"
# --------------

session = sagemaker.Session(boto_session=boto3.Session(region_name=REGION))

# Upload data to S3
s3_input = session.upload_data("data/", bucket=BUCKET, key_prefix=S3_DATA_PREFIX)
print(f"Data uploaded to: {s3_input}")

estimator = SKLearn(
    entry_point="sagemaker_train.py",
    role=ROLE_ARN,
    instance_type="ml.m5.large",
    instance_count=1,
    framework_version="1.2-1",
    py_version="py3",
    sagemaker_session=session,
    dependencies=["requirements.txt"],
)

estimator.fit({"train": s3_input})
print("Training complete. Model artifacts at:", estimator.model_data)
