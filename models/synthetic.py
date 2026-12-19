#!/usr/bin/env python3
"""Write the synthetic GGUF files of the transformer sweeps: random weights at each shape.

Latency, energy and memory depend on a transformer's shapes, not on its weights, so the
design-space sweeps run on random weights, written with GGUF's own writer (gguf-py, the
`gguf` package, which synapse's reader is validated against). The precision of each scheme
is measured on released models instead (issue 5).

An encoder file holds L ViT encoder blocks under the tensor names of a llama.cpp mmproj
file (v.blk.<l>.ln1.weight, attn_q.weight, ...; clip.cpp's SigLIP layout), with its shape
in the keys eaw.encoder.*:

    eaw.encoder.embedding_length         d_model
    eaw.encoder.attention.head_count     heads
    eaw.encoder.feed_forward_length      FFN width (4 d_model by default)
    eaw.encoder.block_count              L
    eaw.encoder.attention.layer_norm_epsilon

A decoder file is a Llama model (general.architecture "llama"), which synapse's load_llama
builds as llama.cpp's llm_build_llama does: token_embd, L blocks (blk.<l>.attn_norm,
attn_q, attn_k, attn_v, attn_output, ffn_norm, ffn_gate, ffn_up, ffn_down), output_norm,
and the output projection tied to token_embd. Its shape is in the llama.* keys.

Both record what wrote them: eaw.synthetic.seed and eaw.synthetic.writer (gguf-py's
version). The weights are uniform in +-1/sqrt(fan_in), so each product keeps its input's
scale; the norm weights are 1 + 0.1 N(0, 1), the encoder's biases 0.02 N(0, 1), and the
token embeddings N(0, 1/d_model), so the tied output projection's logits have a spread of
about 1 and the next-token distribution is not one-hot (its KL divergence measures
something). One seed always gives the same weights.

Usage:
  python models/synthetic.py encoder --d-model 256 --heads 4 [--ffn F] [--layers L]
                                     [--seed 1] --out models/cache/encoder-d256.gguf
  python models/synthetic.py decoder --d-model 256 --heads 4 [--kv-heads K] [--ffn F]
                                     [--layers L] [--vocab V] [--seed 1] --out FILE
  python models/synthetic.py sweep [--dir models/cache]   # every sweep shape, both kinds
"""

import argparse
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

import gguf

ARCH = "eaw.encoder"
EPS = 1e-6                # SigLIP's LayerNorm epsilon
RMS_EPS = 1e-5            # Llama's RMSNorm epsilon
ROPE_BASE = 10000.0
CONTEXT = 4096            # llama.context_length: the positions the model was "trained" for
VOCAB = 1024              # small, so a step is its blocks and not its output projection
# (d_model, heads): the plan's encoder shapes. A decoder of the same width has as many KV
# heads and a SwiGLU FFN of about 8/3 d_model, rounded up to a multiple of 256 (K-quants'
# block): 768, 1024, 2048.
SWEEP = ((256, 4), (384, 6), (768, 12))


def decoder_ffn(d_model):
    return -(-(8 * d_model) // (3 * 256)) * 256


def _suffix(heads, default_heads, ffn, default_ffn, layers, extra=()):
    name = ""
    if heads != default_heads:
        name += "-h%d" % heads
    for tag, value, default in extra:
        if value != default:
            name += "-%s%d" % (tag, value)
    if ffn != default_ffn:
        name += "-f%d" % ffn
    if layers != 1:
        name += "-l%d" % layers
    return name


def encoder_name(d_model, heads, ffn, layers):
    """The file name of a shape: encoder-d256.gguf for the sweep's shapes, longer otherwise."""
    return "encoder-d%d%s.gguf" % (d_model, _suffix(heads, dict(SWEEP).get(d_model), ffn, 4 * d_model, layers))


def decoder_name(d_model, heads, kv_heads, ffn, layers, vocab):
    """decoder-d256.gguf for the sweep's shapes, longer otherwise."""
    return "decoder-d%d%s.gguf" % (d_model, _suffix(heads, dict(SWEEP).get(d_model), ffn, decoder_ffn(d_model),
                                                    layers, (("kv", kv_heads, heads), ("v", vocab, VOCAB))))


def _check(d_model, heads, ffn, layers, seed):
    if d_model < 1 or heads < 1 or ffn < 1 or layers < 1:
        raise ValueError("d_model, heads, ffn and layers must be positive")
    if d_model % heads:
        raise ValueError("d_model %d is not a multiple of heads %d" % (d_model, heads))
    if not 0 <= seed < 2 ** 32:
        raise ValueError("the seed %d is not a uint32, as the file records it" % seed)


class _Random:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def linear(self, rows, cols):
        """A weight of `rows` outputs by `cols` inputs: numpy shape (rows, cols), which GGUF
        stores as ne = [cols, rows], the layout synapse's reader binds."""
        a = 1.0 / np.sqrt(cols)
        return self.rng.uniform(-a, a, size=(rows, cols)).astype(np.float32)

    def vector(self, n, mean, sd):
        return (mean + sd * self.rng.standard_normal(n)).astype(np.float32)


def _write(path, arch, seed, keys, tensors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(path), arch)
    for add, key, value in keys:
        getattr(w, add)(key, value)
    w.add_uint32("eaw.synthetic.seed", seed)
    w.add_string("eaw.synthetic.writer", "gguf-py " + metadata.version("gguf"))
    for name, t in tensors:
        w.add_tensor(name, t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def write_encoder(path, d_model, heads, ffn=None, layers=1, seed=1):
    """Write L encoder blocks of random F32 weights to path. Returns path."""
    ffn = 4 * d_model if ffn is None else ffn
    _check(d_model, heads, ffn, layers, seed)
    r = _Random(seed)
    tensors = []
    for layer in range(layers):
        blk = "v.blk.%d." % layer
        tensors += [(blk + name, t) for name, t in (
            ("ln1.weight", r.vector(d_model, 1.0, 0.1)), ("ln1.bias", r.vector(d_model, 0.0, 0.02)),
            ("attn_q.weight", r.linear(d_model, d_model)), ("attn_q.bias", r.vector(d_model, 0.0, 0.02)),
            ("attn_k.weight", r.linear(d_model, d_model)), ("attn_k.bias", r.vector(d_model, 0.0, 0.02)),
            ("attn_v.weight", r.linear(d_model, d_model)), ("attn_v.bias", r.vector(d_model, 0.0, 0.02)),
            ("attn_out.weight", r.linear(d_model, d_model)), ("attn_out.bias", r.vector(d_model, 0.0, 0.02)),
            ("ln2.weight", r.vector(d_model, 1.0, 0.1)), ("ln2.bias", r.vector(d_model, 0.0, 0.02)),
            ("ffn_up.weight", r.linear(ffn, d_model)), ("ffn_up.bias", r.vector(ffn, 0.0, 0.02)),
            ("ffn_down.weight", r.linear(d_model, ffn)), ("ffn_down.bias", r.vector(d_model, 0.0, 0.02)),
        )]
    keys = [("add_uint32", ARCH + ".embedding_length", d_model),
            ("add_uint32", ARCH + ".attention.head_count", heads),
            ("add_uint32", ARCH + ".feed_forward_length", ffn),
            ("add_uint32", ARCH + ".block_count", layers),
            ("add_float32", ARCH + ".attention.layer_norm_epsilon", EPS)]
    return _write(path, ARCH, seed, keys, tensors)


def write_decoder(path, d_model, heads, kv_heads=None, ffn=None, layers=1, vocab=VOCAB, seed=1, extra_keys=()):
    """Write a Llama model of L blocks of random F32 weights to path. Returns path.
    extra_keys: more (GGUFWriter method, key, value) metadata, for the tests."""
    kv_heads = heads if kv_heads is None else kv_heads
    ffn = decoder_ffn(d_model) if ffn is None else ffn
    _check(d_model, heads, ffn, layers, seed)
    if kv_heads < 1 or heads % kv_heads:
        raise ValueError("heads %d is not a multiple of kv_heads %d" % (heads, kv_heads))
    if vocab < 1:
        raise ValueError("vocab must be positive")
    hd = d_model // heads
    if hd % 2:
        raise ValueError("the head dimension %d is odd: RoPE rotates pairs" % hd)
    r = _Random(seed)
    embd = r.rng.standard_normal((vocab, d_model)) / np.sqrt(d_model)
    tensors = [("token_embd.weight", embd.astype(np.float32))]
    for layer in range(layers):
        blk = "blk.%d." % layer
        tensors += [(blk + name, t) for name, t in (
            ("attn_norm.weight", r.vector(d_model, 1.0, 0.1)),
            ("attn_q.weight", r.linear(d_model, d_model)),
            ("attn_k.weight", r.linear(kv_heads * hd, d_model)),
            ("attn_v.weight", r.linear(kv_heads * hd, d_model)),
            ("attn_output.weight", r.linear(d_model, d_model)),
            ("ffn_norm.weight", r.vector(d_model, 1.0, 0.1)),
            ("ffn_gate.weight", r.linear(ffn, d_model)),
            ("ffn_up.weight", r.linear(ffn, d_model)),
            ("ffn_down.weight", r.linear(d_model, ffn)),
        )]
    tensors.append(("output_norm.weight", r.vector(d_model, 1.0, 0.1)))
    keys = [("add_uint32", "llama.block_count", layers),
            ("add_uint32", "llama.embedding_length", d_model),
            ("add_uint32", "llama.feed_forward_length", ffn),
            ("add_uint32", "llama.attention.head_count", heads),
            ("add_uint32", "llama.attention.head_count_kv", kv_heads),
            ("add_uint32", "llama.context_length", CONTEXT),
            ("add_float32", "llama.attention.layer_norm_rms_epsilon", RMS_EPS),
            ("add_float32", "llama.rope.freq_base", ROPE_BASE),
            ("add_uint32", "llama.vocab_size", vocab)] + list(extra_keys)
    return _write(path, "llama", seed, keys, tensors)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    e = sub.add_parser("encoder", help="one encoder file")
    e.add_argument("--d-model", type=int, required=True)
    e.add_argument("--heads", type=int, required=True)
    e.add_argument("--ffn", type=int, help="FFN width (default 4 d_model)")
    e.add_argument("--layers", type=int, default=1)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--out", required=True)
    dec = sub.add_parser("decoder", help="one decoder (Llama) file")
    dec.add_argument("--d-model", type=int, required=True)
    dec.add_argument("--heads", type=int, required=True)
    dec.add_argument("--kv-heads", type=int, help="KV heads (default: heads)")
    dec.add_argument("--ffn", type=int, help="SwiGLU FFN width (default about 8/3 d_model)")
    dec.add_argument("--layers", type=int, default=1)
    dec.add_argument("--vocab", type=int, default=VOCAB)
    dec.add_argument("--seed", type=int, default=1)
    dec.add_argument("--out", required=True)
    s = sub.add_parser("sweep", help="the sweep's encoder and decoder files")
    s.add_argument("--dir", default=str(Path(__file__).resolve().parent / "cache"))
    s.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    try:
        if a.what == "encoder":
            print(write_encoder(a.out, a.d_model, a.heads, a.ffn, a.layers, a.seed))
        elif a.what == "decoder":
            print(write_decoder(a.out, a.d_model, a.heads, a.kv_heads, a.ffn, a.layers, a.vocab, a.seed))
        else:
            for d, h in SWEEP:
                print(write_encoder(Path(a.dir) / encoder_name(d, h, 4 * d, 1), d, h, seed=a.seed))
                print(write_decoder(Path(a.dir) / decoder_name(d, h, h, decoder_ffn(d), 1, VOCAB), d, h,
                                    seed=a.seed))
    except ValueError as err:
        print("synthetic.py: %s" % err, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
