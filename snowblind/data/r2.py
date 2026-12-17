"""Thin Cloudflare R2 (S3-compatible) client built from the repo .env."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"
_TRANSFER_CONFIG = TransferConfig(
    multipart_threshold=64 * 1024 * 1024,
    multipart_chunksize=64 * 1024 * 1024,
    max_concurrency=4,
)


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"missing {name} in environment or {ENV_FILE}")
    return value


class R2Client:
    """Bucket-scoped client; use one instance across threads for parallel downloads."""

    def __init__(self, bucket: str | None = None, env_file: str | Path | None = None):
        load_dotenv(env_file or ENV_FILE)
        account_id = _require("R2_ACCOUNT_ID")
        self.bucket = bucket or _require("R2_BUCKET")
        self._client_kwargs = {
            "endpoint_url": f"https://{account_id}.r2.cloudflarestorage.com",
            "region_name": "auto",
            "aws_access_key_id": _require("R2_ACCESS_KEY_ID"),
            "aws_secret_access_key": _require("R2_SECRET_ACCESS_KEY"),
            "config": Config(
                retries={"max_attempts": 5, "mode": "standard"},
                signature_version="s3v4",
            ),
        }
        self._local = threading.local()

    def _s3(self):
        # One boto3 client per thread; creating one per call is slow and sharing
        # sessions across threads is not supported in every botocore version.
        client = getattr(self._local, "client", None)
        if client is None:
            client = boto3.session.Session().client("s3", **self._client_kwargs)
            self._local.client = client
        return client

    def exists(self, key: str) -> bool:
        try:
            self._s3().head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
                return False
            raise

    def list_objects(self, prefix: str = "") -> list[dict]:
        """Return {key, size} for every object under prefix."""
        objects: list[dict] = []
        paginator = self._s3().get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            objects.extend(
                {"key": item["Key"], "size": item["Size"]}
                for item in page.get("Contents", [])
            )
        return objects

    def list(self, prefix: str = "") -> list[str]:
        return [item["key"] for item in self.list_objects(prefix)]

    def count(self, prefix: str = "") -> int:
        return len(self.list(prefix))

    def upload_file(self, path: str | Path, key: str) -> None:
        self._s3().upload_file(
            str(path), self.bucket, key, Config=_TRANSFER_CONFIG
        )

    def upload_bytes(self, data: bytes, key: str, content_type: str | None = None) -> None:
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Key": key, "Body": data}
        if content_type:
            kwargs["ContentType"] = content_type
        self._s3().put_object(**kwargs)

    def put_json(self, value: Any, key: str) -> None:
        payload = json.dumps(value, indent=1).encode()
        self.upload_bytes(payload, key, content_type="application/json")

    def get_bytes(self, key: str) -> bytes:
        return self._s3().get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def get_json(self, key: str) -> Any:
        return json.loads(self.get_bytes(key).decode())

    def download_file(self, key: str, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._s3().download_file(self.bucket, key, str(target), Config=_TRANSFER_CONFIG)
        return target

    def download_many(
        self, keys: list[str], dest_root: str | Path, workers: int = 8
    ) -> list[Path]:
        """Download keys in parallel under dest_root/<key>, returning local paths."""
        dest = Path(dest_root)

        def fetch(key: str) -> Path:
            return self.download_file(key, dest / key)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fetch, keys))

    def delete(self, key: str) -> None:
        self._s3().delete_object(Bucket=self.bucket, Key=key)
