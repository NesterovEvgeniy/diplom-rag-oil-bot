from uuid import uuid4


def generate_request_id() -> str:
    return uuid4().hex


__all__ = ["generate_request_id"]
