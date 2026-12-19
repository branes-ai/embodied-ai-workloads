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
    eaw.synthetic.seed, eaw.synthetic.writer   what wrote it: the seed and gguf-py's version

The weights are uniform in +-1/sqrt(fan_in), so each product keeps its input's scale; the
LayerNorm weights are 1 + 0.1 N(0, 1), and the biases 0.02 N(0, 1). One seed always gives
the same weights.

Usage:
  python models/synthetic.py encoder --d-model 256 --heads 4 [--ffn F] [--layers L]
                                     [--seed 1] --out models/cache/encoder-d256.gguf
  python models/synthetic.py sweep [--dir models/cache]   # the sweep's shapes: d_model
                                                          # 256, 384, 768 (heads 4, 6, 12)
"""

import argparse
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

import gguf

ARCH = "eaw.encoder"
EPS = 1e-6               # SigLIP's LayerNorm epsilon
SWEEP = ((256, 4), (384, 6), (768, 12))   # (d_model, heads): the plan's encoder shapes


def encoder_name(d_model, heads, ffn, layers):
    """The file name of a shape: encoder-d256.gguf for the sweep's shapes, longer otherwise."""
    name = "encoder-d%d" % d_model
    if heads != dict(SWEEP).get(d_model):
        name += "-h%d" % heads
    if ffn != 4 * d_model:
        name += "-f%d" % ffn
    if layers != 1:
        name += "-l%d" % layers
    return name + ".gguf"


def write_encoder(path, d_model, heads, ffn=None, layers=1, seed=1):
    """Write L encoder blocks of random F32 weights to path. Returns path."""
    ffn = 4 * d_model if ffn is None else ffn
    if d_model < 1 or heads < 1 or ffn < 1 or layers < 1:
        raise ValueError("d_model, heads, ffn and layers must be positive")
    if d_model % heads:
        raise ValueError("d_model %d is not a multiple of heads %d" % (d_model, heads))
    if not 0 <= seed < 2 ** 32:
        raise ValueError("the seed %d is not a uint32, as the file records it" % seed)
    rng = np.random.default_rng(seed)

    def linear(rows, cols):
        a = 1.0 / np.sqrt(cols)
        return rng.uniform(-a, a, size=(rows, cols)).astype(np.float32)

    def vector(n, mean, sd):
        return (mean + sd * rng.standard_normal(n)).astype(np.float32)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(path), ARCH)
    w.add_uint32(ARCH + ".embedding_length", d_model)
    w.add_uint32(ARCH + ".attention.head_count", heads)
    w.add_uint32(ARCH + ".feed_forward_length", ffn)
    w.add_uint32(ARCH + ".block_count", layers)
    w.add_float32(ARCH + ".attention.layer_norm_epsilon", EPS)
    w.add_uint32("eaw.synthetic.seed", seed)
    w.add_string("eaw.synthetic.writer", "gguf-py " + metadata.version("gguf"))
    for layer in range(layers):
        blk = "v.blk.%d." % layer
        # A weight of `rows` outputs by `cols` inputs: numpy shape (rows, cols), which
        # GGUF stores as ne = [cols, rows], the layout synapse's reader binds.
        tensors = [
            ("ln1.weight", vector(d_model, 1.0, 0.1)), ("ln1.bias", vector(d_model, 0.0, 0.02)),
            ("attn_q.weight", linear(d_model, d_model)), ("attn_q.bias", vector(d_model, 0.0, 0.02)),
            ("attn_k.weight", linear(d_model, d_model)), ("attn_k.bias", vector(d_model, 0.0, 0.02)),
            ("attn_v.weight", linear(d_model, d_model)), ("attn_v.bias", vector(d_model, 0.0, 0.02)),
            ("attn_out.weight", linear(d_model, d_model)), ("attn_out.bias", vector(d_model, 0.0, 0.02)),
            ("ln2.weight", vector(d_model, 1.0, 0.1)), ("ln2.bias", vector(d_model, 0.0, 0.02)),
            ("ffn_up.weight", linear(ffn, d_model)), ("ffn_up.bias", vector(ffn, 0.0, 0.02)),
            ("ffn_down.weight", linear(d_model, ffn)), ("ffn_down.bias", vector(d_model, 0.0, 0.02)),
        ]
        for name, t in tensors:
            w.add_tensor(blk + name, t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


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
    s = sub.add_parser("sweep", help="the sweep's encoder files")
    s.add_argument("--dir", default=str(Path(__file__).resolve().parent / "cache"))
    s.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    try:
        if a.what == "encoder":
            print(write_encoder(a.out, a.d_model, a.heads, a.ffn, a.layers, a.seed))
        else:
            for d, h in SWEEP:
                print(write_encoder(Path(a.dir) / encoder_name(d, h, 4 * d, 1), d, h, seed=a.seed))
    except ValueError as err:
        print("synthetic.py: %s" % err, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
