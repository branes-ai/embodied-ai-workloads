"""models/kquants.py gives ggml's Q4_K and Q6_K bytes, bit for bit.

GGML_SHA256 holds the SHA-256 of what ggml's quantize_row_q4_K_ref and quantize_row_q6_K_ref
(llama.cpp e6f2ec01f, ggml/src/ggml-quants.c compiled with -O2 -ffp-contract=off) write for
each input of cases(). The inputs come from integer arithmetic, so they are the same on
every machine and numpy version.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))

import gguf  # noqa: E402
import kquants  # noqa: E402


def _lcg(seed, shape):
    """Uniform in [-1, 1): a 64-bit LCG's top 24 bits, exactly representable in float32."""
    n = int(np.prod(shape))
    out = np.empty(n, np.uint64)
    s = np.uint64(seed)
    a, c = np.uint64(6364136223846793005), np.uint64(1442695040888963407)
    with np.errstate(over="ignore"):
        for i in range(n):
            s = a * s + c
            out[i] = s >> np.uint64(40)
    return ((out.astype(np.float64) - 2 ** 23) / 2 ** 23).astype(np.float32).reshape(shape)


def cases():
    u = _lcg(1, (16, 512))
    sparse = np.where(_lcg(2, (4, 512)) > 0.9, _lcg(3, (4, 512)), 0).astype(np.float32)
    mixed = _lcg(4, (2, 256))
    mixed[:, 0:16] = 0          # a zero Q6_K sub-block
    mixed[:, 32:64] = 0         # a zero Q4_K sub-block
    return {
        "uniform": u * np.float32(0.0625),               # the synthetic weights' range
        "cubed": u * u * u,                              # heavier tails (no pow: libm may differ)
        "positive": np.abs(_lcg(5, (2, 256))) + np.float32(0.125),
        "negative": -np.abs(_lcg(6, (2, 256))) - np.float32(0.125),
        "zeros": np.zeros((1, 256), np.float32),
        "constant": np.full((1, 256), 0.5, np.float32),
        "ties": np.round(_lcg(7, (2, 256)) * 8) / 8,     # many equal values
        "sparse": sparse,
        "mixed": mixed,
        "huge": _lcg(8, (1, 256)) * np.float32(4096),
    }


GGML_SHA256 = {
    ("uniform", "q4_k"): "caccf5780153ae5af1bcf423c8a1065e5b882beff66714767be807430306ac66",
    ("uniform", "q6_k"): "ce7b739b43facc36b2a2fccb9369cdee8060c14110a801baff93bc7b05b2d3de",
    ("cubed", "q4_k"): "180c8aa3a5dcb41a3c5f59f2b14a349e55f10a1c23d7766c7984702d74e18138",
    ("cubed", "q6_k"): "ecc123d7901d222dcf841174f5c3ca8d5f5412faf6c48d84aeb1452dc297f447",
    ("positive", "q4_k"): "c108e0db3dd93ffe4035ecff4b4d3fed0faa8f58f8c250aa881dc82e00d2af92",
    ("positive", "q6_k"): "9fdd28e9a016f5e37b45dc34a0bac808d19597b7956da0f2297784f151f56deb",
    ("negative", "q4_k"): "9ff5f801108f9bc1148e69a1d5ccbd938a67f148dab7c36f9e2f2afd5f1d812c",
    ("negative", "q6_k"): "6a42466f00f9f750ed8ef33f1f66861b91537e7b33d2c9d39b482aa593a5b208",
    ("zeros", "q4_k"): "81c611f35bff79491538b2f7cf201c7597a661a5c549633541c62bdc8af1613f",
    ("zeros", "q6_k"): "9e33403d6e41598a790d339e0efdb72ed9b1700e04655543a888a30a50c9f517",
    ("constant", "q4_k"): "1e6e3e28391a7fad2c181401b522052b0d6ac64b79ba90b59e2b83938f8481e3",
    ("constant", "q6_k"): "14d7097c7886e4f3858cb1b91c7db2e6e0f3439163a8272b83fed309cae64c29",
    ("ties", "q4_k"): "9fcabf7e7301c14ed5c53234976be8348970752de6ea0b518b22bc065917e197",
    ("ties", "q6_k"): "3a2fe6b747518f3f91ae8bddc62bc209c8674b8ee42919b018d79c4ed8989a31",
    ("sparse", "q4_k"): "e0b2286264bb8892d9203d2f2608669432e60d3fb77daf0ac15868b41f2b7dc6",
    ("sparse", "q6_k"): "3b37d90a2e7ee6b860436cea8db079915d44f8edeacb0c6acc421953987dd1e8",
    ("mixed", "q4_k"): "d39926294582777b0d04866c3928cc314dcc4f0e0844bd067e10cf8526653d65",
    ("mixed", "q6_k"): "1cd26cf67d1b815eb91fedaf86104657ec9d37773086a2275ed6ab6978fb5d17",
    ("huge", "q4_k"): "c944643fec6f644c7565bae68b567aaa5b0561078dca53e061e11a9625edba7e",
    ("huge", "q6_k"): "e2ee930b58e1c24675fab22368856c98b9930e786cd468656955bf9bbe0067fe",
}


@pytest.mark.parametrize("name", sorted(cases()))
@pytest.mark.parametrize("scheme", ["q4_k", "q6_k"])
def test_the_bytes_are_ggmls(name, scheme):
    x = cases()[name]
    q = kquants.quantize(x, scheme)
    assert q.dtype == np.uint8 and q.shape == (x.shape[0], x.shape[1] // 256 * kquants.BLOCK_BYTES[scheme])
    assert hashlib.sha256(q.tobytes()).hexdigest() == GGML_SHA256[(name, scheme)]


@pytest.mark.parametrize("scheme,ggml_type,bound", [("q4_k", gguf.GGMLQuantizationType.Q4_K, 0.12),
                                                    ("q6_k", gguf.GGMLQuantizationType.Q6_K, 0.03)])
def test_gguf_reads_back_what_was_quantized(scheme, ggml_type, bound):
    x = cases()["uniform"]
    back = gguf.quants.dequantize(kquants.quantize(x, scheme), ggml_type)
    assert back.shape == x.shape
    assert np.linalg.norm(back - x) / np.linalg.norm(x) < bound
    assert np.all(gguf.quants.dequantize(kquants.quantize(cases()["zeros"], scheme), ggml_type) == 0)


def test_rows_that_are_not_whole_blocks_and_non_finite_values_are_refused():
    with pytest.raises(ValueError, match="multiple of 256"):
        kquants.quantize(np.zeros((2, 384), np.float32), "q4_k")
    bad = np.zeros((1, 256), np.float32)
    bad[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        kquants.quantize(bad, "q6_k")
