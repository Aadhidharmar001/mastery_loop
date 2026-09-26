"""
MasteryLoop - S3 / MinIO Media Bucket Initializer
Creates the required media bucket for question attachments and images.
"""
import os
import sys
from minio import Minio

def init_bucket():
    endpoint = os.environ.get("MINIO_ENDPOINT", "minio:9000")
    user = os.environ.get("MINIO_ROOT_USER", "mastery")
    password = os.environ.get("MINIO_ROOT_PASSWORD", "mastery_dev_2026")
    bucket = os.environ.get("MINIO_BUCKET_MEDIA", "item-media")

    print(f"Connecting to MinIO at {endpoint}...")
    client = Minio(endpoint, access_key=user, secret_key=password, secure=False)

    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
        print(f"Created MinIO bucket '{bucket}'.")
    else:
        print(f"MinIO bucket '{bucket}' already exists.")

if __name__ == "__main__":
    try:
        init_bucket()
    except Exception as e:
        print(f"Failed to initialize MinIO bucket: {e}", file=sys.stderr)
        sys.exit(1)
