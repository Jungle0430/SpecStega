"""Keyed randomness shared by the sender and the receiver."""
import hashlib

import numpy as np
import torch


class KeyedRandomness:
    """Every random value of the scheme is SHAKE-256(key || text context || position || label).

    The security proof needs the message pad K_t, the permutation pi_t and the sender's sampling
    randomness to be mutually independent and never reused. Distinct labels separate the three uses,
    the position t separates tokens, and the text context (nonce and prompt) separates stego texts,
    so sending two texts for the same prompt does not reuse a pad.
    """

    def __init__(self, pseudo_stream, key_stream, private_key: str):
        digest = hashlib.sha256()
        for part in (
            np.asarray(pseudo_stream, dtype=np.uint8).tobytes(),
            np.asarray(key_stream, dtype=np.uint8).tobytes(),
            private_key.encode("utf-8"),
        ):
            digest.update(hashlib.sha256(part).digest())
        self._key = digest.digest()
        self._context = None

    def start_text(self, prompt_ids, nonce: int):
        prompt = np.asarray(prompt_ids.detach().cpu(), dtype=np.int64).tobytes()
        self._context = hashlib.sha256(nonce.to_bytes(8, "big") + prompt).digest()

    def _bytes(self, label: str, t: int, length: int) -> bytes:
        seed = self._key + self._context + t.to_bytes(8, "big") + label.encode("ascii")
        return hashlib.shake_256(seed).digest(length)

    def pad(self, t: int, length: int) -> int:
        """K_t: `length` pseudo-random bits, returned as an integer."""
        return int.from_bytes(self._bytes("pad", t, 8), "big") >> (64 - length)

    def permutation(self, t: int, size: int, device) -> torch.LongTensor:
        """pi_t: a uniform shuffle of the token intervals, identical on CPU and GPU."""
        sort_keys = np.frombuffer(self._bytes("permutation", t, 8 * size), dtype="<i8").copy()
        return torch.from_numpy(sort_keys).to(device).argsort(stable=True)

    def uniform(self, label: str, t: int) -> float:
        """A value in [0, 1) that only the sender uses."""
        return (int.from_bytes(self._bytes(label, t, 8), "big") >> 11) * 2.0**-53
