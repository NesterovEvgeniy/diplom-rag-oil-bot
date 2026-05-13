import mimetypes
from pathlib import Path
from urllib.parse import quote

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from src.settings import get_settings


class ObjectStorageClient:
    def __init__(
        self,
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        region_name: str | None = None,
        bucket_name: str | None = None,
        public_base_url: str | None = None,
        force_path_style: bool | None = None,
        presign_expires_seconds: int | None = None,
        sources_prefix: str | None = None,
    ) -> None:
        settings = get_settings()
        self.endpoint_url = endpoint_url if endpoint_url is not None else settings.s3_endpoint
        self.region_name = region_name if region_name is not None else settings.s3_region
        self.bucket_name = bucket_name if bucket_name is not None else settings.s3_bucket_sources
        self.public_base_url = (
            public_base_url if public_base_url is not None else settings.s3_public_base_url
        )
        self.force_path_style = (
            force_path_style if force_path_style is not None else settings.s3_force_path_style
        )
        self.presign_expires_seconds = (
            presign_expires_seconds
            if presign_expires_seconds is not None
            else settings.s3_presign_expires_seconds
        )
        self.sources_prefix = sources_prefix if sources_prefix is not None else settings.s3_sources_prefix

        resolved_access_key = access_key if access_key is not None else settings.s3_access_key
        resolved_secret_key = secret_key if secret_key is not None else settings.s3_secret_key
        addressing_style = "path" if self.force_path_style else "virtual"
        self.client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=resolved_access_key,
            aws_secret_access_key=resolved_secret_key,
            region_name=self.region_name,
            config=Config(s3={"addressing_style": addressing_style}),
        )

    def build_object_key(self, filename: str, sha256: str | None = None) -> str:
        safe_filename = Path(filename).name
        if not safe_filename:
            raise ValueError("filename must not be empty")
        if "/" in safe_filename or "\\" in safe_filename:
            raise ValueError("filename must not contain path separators")

        prefix = self.sources_prefix.strip("/")
        if sha256:
            parts = [prefix, sha256.strip("/"), safe_filename]
        else:
            parts = [prefix, safe_filename]
        return "/".join(part for part in parts if part)

    def upload_pdf(self, file_path: str | Path, object_key: str | None = None) -> str:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() != ".pdf":
            raise ValueError("only PDF files can be uploaded")

        resolved_object_key = object_key if object_key is not None else self.build_object_key(path.name)
        content_type = mimetypes.types_map.get(".pdf", "application/pdf")
        self.client.upload_file(
            Filename=str(path),
            Bucket=self.bucket_name,
            Key=resolved_object_key,
            ExtraArgs={"ContentType": content_type},
        )
        return resolved_object_key

    def object_exists(self, object_key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket_name, Key=object_key)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code")
            if error_code in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
        return True

    def get_object_bytes(self, object_key: str) -> bytes:
        response = self.client.get_object(Bucket=self.bucket_name, Key=object_key)
        body = response["Body"]
        try:
            return body.read()
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()

    def build_public_url(self, object_key: str) -> str:
        if self.public_base_url:
            base_url = self.public_base_url
        else:
            base_url = f"{self.endpoint_url.rstrip('/')}/{self.bucket_name}"
        return f"{base_url.rstrip('/')}/{_encode_object_key_for_url(object_key)}"

    def build_presigned_url(self, object_key: str, expires_seconds: int | None = None) -> str:
        resolved_expires = (
            expires_seconds if expires_seconds is not None else self.presign_expires_seconds
        )
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket_name, "Key": object_key},
            ExpiresIn=resolved_expires,
        )


def _encode_object_key_for_url(object_key: str) -> str:
    return "/".join(quote(part) for part in object_key.split("/"))


__all__ = ["ObjectStorageClient"]
