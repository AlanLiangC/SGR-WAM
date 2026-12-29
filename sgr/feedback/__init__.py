"""Learning from the observed consequences of contact in autonomous control."""

import hashlib
import json

RELEASE = "776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63"


def manifest_hash(meta):
    """Bind behavior settings (including gates and schedulers) as well as tensor hashes."""
    return hashlib.sha256(
        json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
