"""Tests for scripts/rsi3_ed25519.py — RFC 8032 Ed25519 correctness.

Run: python3 -m pytest tests/test_rsi3_ed25519.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_ed25519 as ed

# RFC 8032 section 7.1 TEST 1 and TEST 2.
SK1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
PK1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
SIG1 = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"

SK2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
PK2 = "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
SIG2 = (
    "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
    "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
)


def test_publickey_test1():
    assert ed.publickey(SK1).hex() == PK1


def test_sign_test1_empty_message():
    assert ed.sign(b"", SK1).hex() == SIG1


def test_sign_test2_one_byte_message():
    assert ed.sign(b"\x72", SK2).hex() == SIG2
    assert ed.publickey(SK2).hex() == PK2


def test_verify_accepts_rfc_vectors():
    assert ed.verify(b"", bytes.fromhex(SIG1), bytes.fromhex(PK1))
    assert ed.verify(b"\x72", bytes.fromhex(SIG2), bytes.fromhex(PK2))


def test_keygen_roundtrip():
    sk, pk = ed.keygen()
    assert len(sk) == 32 and len(pk) == 32
    assert ed.publickey(sk) == pk
    sig = ed.sign(b"payload", sk)
    assert ed.verify(b"payload", sig, pk)


def test_verify_rejects_tampered_message_and_signature():
    sk, pk = ed.keygen()
    sig = ed.sign(b"payload", sk)
    assert not ed.verify(b"payload2", sig, pk)
    bad = bytearray(sig)
    bad[10] ^= 0x01
    assert not ed.verify(b"payload", bytes(bad), pk)
    assert not ed.verify(b"payload", sig, bytes(32))
    assert not ed.verify(b"payload", sig[:32], pk)  # short sig


def test_verify_rejects_malformed_keys():
    sk, pk = ed.keygen()
    sig = ed.sign(b"x", sk)
    assert not ed.verify(b"x", sig, b"\x00" * 31)
    assert not ed.verify(b"x", sig, b"\x00" * 33)


def test_sign_rejects_bad_secret_length():
    import pytest

    with pytest.raises(ValueError):
        ed.sign(b"x", b"short")
    with pytest.raises(ValueError):
        ed.publickey(b"")
