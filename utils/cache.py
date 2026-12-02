import hashlib


def get_file_hash(file_bytes: bytes) -> str:
    """Return SHA-256 hash of the PDF content."""

    return hashlib.sha256(file_bytes).hexdigest()
