"""The Core ML models of dispatch-latency's Neural Engine back end.

    python3 coreml_models.py OUTDIR [--chain 1000] [--shape 1,256,1,256]   (needs coremltools)

Writes addK.mlpackage for K = 1, 2, 4, ... up to --chain: a chain of K dependent fp16
adds, the first of the input and a constant, each later one of the running sum and
the input. Both operands are non-constant, so no constant folding collapses the
chain (the script counts the adds in each saved model).

Core ML chooses the device per op by cost and has no Neural-Engine-only setting:
it keeps a lone add on the CPU, and sends a chain to the Neural Engine. The Neural
Engine takes rank-4 (1, C, H, W) tensors; dispatch-coreml reports the device Core
ML planned for each model, and the shortest chain planned on the Neural Engine is
its round trip.
"""
import argparse
import os
import shutil

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def model(n, shape):
    @mb.program(input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def prog(x):
        y = mb.add(x=x, y=np.ones(shape, dtype=np.float16), name="add_0")
        for i in range(1, n):
            y = mb.add(x=y, y=x, name="add_%d" % i)
        return y
    return ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16)


def adds(m):
    return sum(1 for op in m.get_spec().mlProgram.functions["main"].block_specializations[
        "CoreML8"].operations if op.type == "add")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--chain", type=int, default=1000)
    ap.add_argument("--shape", default="1,256,1,256",
                    help="the input's shape; the Neural Engine takes rank-4 (1, C, H, W) tensors")
    a = ap.parse_args()
    shape = tuple(int(d) for d in a.shape.split(","))
    os.makedirs(a.outdir, exist_ok=True)
    # dispatch-coreml times every addK.mlpackage in the directory with one input:
    # remove an earlier sweep's, which may have another shape or chain lengths.
    for old in os.listdir(a.outdir):
        if old.startswith("add") and old.endswith(".mlpackage"):
            shutil.rmtree(os.path.join(a.outdir, old))
    k, ks = 1, []
    while k < a.chain:
        ks.append(k)
        k *= 2
    ks.append(a.chain)
    for k in ks:
        m = model(k, shape)
        if adds(m) != k:
            raise SystemExit("add%d: %d adds after conversion: the chain was folded" % (k, adds(m)))
        m.save(os.path.join(a.outdir, "add%d.mlpackage" % k))
    print("wrote add{%s} of shape %s to %s" % (",".join(map(str, ks)), shape, a.outdir))


if __name__ == "__main__":
    main()
