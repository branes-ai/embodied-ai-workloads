"""The TFLite models of dispatch-latency's Hexagon NPU back end (QNN TFLite delegate).

    python3 tflite_models.py OUTDIR [--chain 1000]   (needs tensorflow)

Writes add1.tflite, one float32 add of a 16-element input and a constant, and
addN.tflite, a chain of N dependent adds, each of the running sum and the input.
TensorFlow's optimizer rewrites a chain of plain adds into one AddN, so the chain
alternates the add with a multiply by a second input, which it cannot fold; the
script counts the ADD ops in the converted model and refuses a collapsed chain.
"""
import argparse
import os

import tensorflow as tf

SHAPE = (1, 16)


def convert(fn, inputs):
    conc = tf.function(fn, input_signature=inputs).get_concrete_function()
    return tf.lite.TFLiteConverter.from_concrete_functions([conc], fn).convert()


def ops(model):
    it = tf.lite.Interpreter(model_content=model)
    return [o["op_name"] for o in it._get_ops_details()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--chain", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    spec = tf.TensorSpec(SHAPE, tf.float32)

    one = convert(lambda x: x + tf.ones(SHAPE), [spec])

    def chain(x, w):
        y = x
        for _ in range(a.chain):
            y = (y + x) * w
        return y
    many = convert(chain, [spec, spec])

    for name, m, want in (("add1", one, 1), ("addN", many, a.chain)):
        n = ops(m).count("ADD")
        if n != want:
            raise SystemExit("%s: %d ADD ops, not %d: the converter folded the chain" % (name, n, want))
        with open(os.path.join(a.outdir, name + ".tflite"), "wb") as f:
            f.write(m)
        # The op count beside the model, for qnn_tflite.sh's per-op division.
        with open(os.path.join(a.outdir, name + ".ops"), "w") as f:
            f.write("%d\n" % len(ops(m)))
        print("%s.tflite: %d ADD of %d ops" % (name, n, len(ops(m))))


if __name__ == "__main__":
    main()
