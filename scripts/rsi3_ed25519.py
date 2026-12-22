#!/usr/bin/env python3
"""Minimal pure-Python Ed25519 (RFC 8032) for signing pipeline manifests.

Stdlib-only on purpose: the RSI-3 scripts run on hosts that may not carry a
crypto wheel, and a manifest signature only needs correctness, not speed.

Public surface:
    keygen()            -> (secret_key_bytes32, public_key_bytes32)
    publickey(sk)       -> bytes32
    sign(msg, sk)       -> bytes64
    verify(msg, sig, pk)-> bool
    valid_secret/pk checks raise ValueError on malformed input.
"""

from __future__ import annotations

import hashlib
import secrets

# Field and group constants (RFC 8032 section 5.1).
_Q = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _Q - 2, _Q)) % _Q
_I = pow(2, (_Q - 1) // 4, _Q)
_BY = (4 * pow(5, _Q - 2, _Q)) % _Q


def _recover_x(y: int) -> int:
    xx = (y * y - 1) * pow(_D * y * y + 1, _Q - 2, _Q) % _Q
    x = pow(xx, (_Q + 3) // 8, _Q)
    if (x * x - xx) % _Q != 0:
        x = x * _I % _Q
    if x & 1:
        x = _Q - x
    return x


_BX = _recover_x(_BY)
_B = (_BX, _BY)


def _edwards_add(p: tuple[int, int], q: tuple[int, int]) -> tuple[int, int]:
    x1, y1 = p
    x2, y2 = q
    den = pow(1 + _D * x1 * x2 * y1 * y2, _Q - 2, _Q)
    x3 = (x1 * y2 + x2 * y1) * den % _Q
    den2 = pow(1 - _D * x1 * x2 * y1 * y2, _Q - 2, _Q)
    y3 = (y1 * y2 + x1 * x2) * den2 % _Q
    return (x3, y3)


def _scalarmult(p: tuple[int, int], e: int) -> tuple[int, int]:
    q = (0, 1)  # neutral element
    while e > 0:
        if e & 1:
            q = _edwards_add(q, p)
        p = _edwards_add(p, p)
        e >>= 1
    return q


def _encodeint(y: int) -> bytes:
    return y.to_bytes(32, "little")


def _encodepoint(p: tuple[int, int]) -> bytes:
    x, y = p
    bits = bytearray(y.to_bytes(32, "little"))
    bits[31] |= (x & 1) << 7
    return bytes(bits)


def _bit(h: bytes, i: int) -> int:
    return (h[i // 8] >> (i % 8)) & 1


def _decodeint(s: bytes) -> int:
    if len(s) != 32:
        raise ValueError("integer must be 32 bytes")
    return int.from_bytes(s, "little")


def _decodepoint(s: bytes) -> tuple[int, int]:
    if len(s) != 32:
        raise ValueError("point encoding must be 32 bytes")
    y = int.from_bytes(s, "little") & ((1 << 255) - 1)
    sign = (s[31] >> 7) & 1
    if y >= _Q:
        raise ValueError("point y coordinate out of range")
    xx = (y * y - 1) * pow(_D * y * y + 1, _Q - 2, _Q) % _Q
    x = pow(xx, (_Q + 3) // 8, _Q)
    if (x * x - xx) % _Q != 0:
        x = x * _I % _Q
    if (x * x - xx) % _Q != 0:
        raise ValueError("point not on curve")
    if (x & 1) != sign:
        x = _Q - x
    if x == 0 and sign:
        raise ValueError("negative zero point")
    return (x, y)


def _challenge(m: bytes) -> int:
    # RFC 8032 sample sha512_modq: SHA-512 digest little-endian mod group order.
    return int.from_bytes(hashlib.sha512(m).digest(), "little") % _L


def _expand_secret(sk: bytes) -> tuple[int, bytes]:
    if len(sk) != 32:
        raise ValueError("secret key must be 32 bytes")
    h = hashlib.sha512(sk).digest()
    a = 2**254 + sum(2**i * _bit(h, i) for i in range(3, 254))
    return a, h[32:]


def publickey(sk: bytes) -> bytes:
    a, _prefix = _expand_secret(sk)
    return _encodepoint(_scalarmult(_B, a))


def keygen() -> tuple[bytes, bytes]:
    sk = secrets.token_bytes(32)
    return sk, publickey(sk)


def sign(msg: bytes, sk: bytes) -> bytes:
    a, prefix = _expand_secret(sk)
    pk = _encodepoint(_scalarmult(_B, a))
    r = _challenge(prefix + msg)
    r_point = _scalarmult(_B, r)
    k = _challenge(_encodepoint(r_point) + pk + msg)
    s = (r + k * a) % _L
    return _encodepoint(r_point) + _encodeint(s)


def verify(msg: bytes, sig: bytes, pk: bytes) -> bool:
    try:
        if len(sig) != 64 or len(pk) != 32:
            return False
        r_point = _decodepoint(sig[:32])
        a_point = _decodepoint(pk)
        s = _decodeint(sig[32:])
        if s >= _L:
            return False
        h = _challenge(sig[:32] + pk + msg)
        left = _scalarmult(_B, s)
        right = _edwards_add(r_point, _scalarmult(a_point, h))
        return left == right
    except (ValueError, IndexError):
        return False
