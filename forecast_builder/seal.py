"""Seals: proof that a file came unchanged from this builder.

A sealed file is the file's own bytes (an SFWX or SFAIS file before it
is gzipped) followed by a 76-byte seal:

    bytes 0-3    "SEAL"
    bytes 4-11   key ID: the first 8 bytes of the SHA-256 of the public key
    bytes 12-75  Ed25519 signature of every byte before the seal

Readers find the layers through the offsets in the header, so they skip
the seal and older readers are unaffected. A device that is given a file
by another device (with no internet to fetch it again) checks the seal
with the public key it already has, so a file that was cut short,
damaged or changed is not used.

The private key comes from the SEAL_KEY environment variable: the
32-byte Ed25519 private key, base64. Without it files are written with
no seal (local runs and tests). See docs/FORMAT.md.
"""

from __future__ import annotations

import base64
import hashlib
import os

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

MARK = b"SEAL"
SIZE = 4 + 8 + 64

GOOD, BAD, NONE = "good", "bad", "none"


def key_from_text(text: str) -> Ed25519PrivateKey:
    """The private key from its base64 text (the SEAL_KEY secret).

    Spaces and line breaks are ignored and missing "=" padding is put
    back, as a secret pasted by hand often loses them."""
    text = "".join(text.split()).rstrip("=")
    raw = base64.b64decode(text + "=" * (-len(text) % 4), validate=True)
    if len(raw) != 32:
        raise ValueError("SEAL_KEY must be 32 bytes, base64")
    return Ed25519PrivateKey.from_private_bytes(raw)


_env_key: list = []


def env_key() -> Ed25519PrivateKey | None:
    """The key in SEAL_KEY, or None when it is not set or can't be read
    (read once). An unreadable key doesn't stop the build: the files
    are written unsealed, with an error in the log, so forecasts keep
    coming; devices simply won't pass those files on."""
    if not _env_key:
        text = os.environ.get("SEAL_KEY", "").strip()
        key = None
        if text:
            try:
                key = key_from_text(text)
            except ValueError as e:
                print("::error::SEAL_KEY can't be read (%s): files are NOT "
                      "sealed. Set it to the 44-character base64 key." % e)
        _env_key.append(key)
    return _env_key[0]


def public_bytes(key: Ed25519PrivateKey) -> bytes:
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def key_id(public: bytes) -> bytes:
    """The 8-byte ID of a 32-byte public key."""
    return hashlib.sha256(public).digest()[:8]


def seal(data: bytes, key: Ed25519PrivateKey | None) -> bytes:
    """[data] with a seal added, or unchanged when there is no key."""
    if key is None:
        return data
    return data + MARK + key_id(public_bytes(key)) + key.sign(data)


def check(data: bytes, public_keys: list[bytes]) -> str:
    """GOOD if [data] ends in a seal made by one of [public_keys] that
    matches every byte before it, BAD if it ends in a seal that doesn't
    (or by a key not in the list), NONE if it has no seal."""
    if len(data) < SIZE or data[-SIZE:-SIZE + 4] != MARK:
        return NONE
    kid, sig, body = data[-SIZE + 4:-64], data[-64:], data[:-SIZE]
    for pub in public_keys:
        if key_id(pub) == kid:
            try:
                Ed25519PublicKey.from_public_bytes(pub).verify(sig, body)
                return GOOD
            except InvalidSignature:
                return BAD
    return BAD


def describe(key: Ed25519PrivateKey | None) -> str:
    """One line for the build log."""
    if key is None:
        return "SEAL_KEY not set: files are not sealed"
    pub = public_bytes(key)
    return "Files sealed with key %s (public key %s)" % (
        key_id(pub).hex(), base64.b64encode(pub).decode())
