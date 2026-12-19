#!/usr/bin/env python3
"""Fetch the released models of the transformer's precision runs, and write them in each scheme.

The synthetic models (synthetic.py) measure latency, energy and memory; precision needs
trained weights, whose distributions quantization meets in deployment. RELEASES pins the
released files by Hugging Face revision and SHA-256: SmolVLM-256M-Instruct's text model
(a Llama, SmolLM2-135M) and its image encoder (an mmproj file: SigLIP-B/16 at 512 x 512
with the idefics3 projector), both in F16 as ggml-org publishes them.

`schemes` writes each in every scheme of synthetic.SCHEMES: the F16 weights widened to F32,
which is exact, give the reference (smolvlm-256m-f32.gguf), and each scheme quantizes that
reference as synthetic.py quantizes its weights (smolvlm-256m-q4_k.gguf, ...): the classes'
product weights in the scheme (K-quants falling back as llama-quantize's do), every other
tensor as released. The decoder's classes are synthetic.py's, with the untied
output.weight in embd; the encoder's are attn, ffn and proj (the projector, mm.model.fc).
Each file keeps the release's metadata and adds eaw.quant.<class> and eaw.released.* (the
repository, revision, file and SHA-256), which the workloads put in their results.

A machine without network access gets the files copied into its cache; `check` checks
them there.

Usage:
  python models/released.py fetch   [--dir models/cache]   # download, check the SHA-256
  python models/released.py check   [--dir models/cache]   # check files already there
  python models/released.py schemes [--dir models/cache] [--scheme S ...]
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np

import gguf
import synthetic

HF = "https://huggingface.co/{repo}/resolve/{revision}/{file}"
RELEASES = (
    {"slug": "smolvlm-256m", "kind": "decoder",
     "repo": "ggml-org/SmolVLM-256M-Instruct-GGUF", "revision": "b9e4379657e1450d04d02eec8e345667265b0a00",
     "file": "SmolVLM-256M-Instruct-f16.gguf", "size": 327809728,
     "sha256": "2f0cf33ce293f1a17b094e13e57f7ebd660ad6c0467a5e567a753e333a0c2429"},
    {"slug": "smolvlm-256m-mmproj", "kind": "encoder",
     "repo": "ggml-org/SmolVLM-256M-Instruct-GGUF", "revision": "b9e4379657e1450d04d02eec8e345667265b0a00",
     "file": "mmproj-SmolVLM-256M-Instruct-f16.gguf", "size": 190031616,
     "sha256": "0802360aca1748f112ea510b8ff277c65b1361c8ef30ed89b83c9c7a60d08e96"},
)
CLASSES = {"decoder": dict(synthetic.DECODER_CLASSES, embd=("token_embd", "output")),
           "encoder": {"attn": ("attn_q", "attn_k", "attn_v", "attn_out"), "ffn": ("ffn_up", "ffn_down"),
                       "proj": ("fc",)}}
# The writer sets these itself, or they would be wrong for a file in another scheme.
SKIP_KEYS = ("GGUF.", "general.architecture", "general.file_type", "general.quantization_version", "eaw.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(release, directory):
    """Raises ValueError unless the release is in directory with its size and SHA-256."""
    path = Path(directory) / release["file"]
    if not path.is_file():
        raise ValueError("%s is not in %s: run `released.py fetch`, or copy it there" % (release["file"], directory))
    if path.stat().st_size != release["size"] or sha256(path) != release["sha256"]:
        raise ValueError("%s is not the file pinned at %s@%s (its size or SHA-256 differs)"
                         % (path, release["repo"], release["revision"][:7]))
    return path


def fetch(release, directory, url=HF):
    """Download a release into directory unless it is there already, then check it. A
    download that does not check out is removed."""
    path = Path(directory) / release["file"]
    try:
        return check(release, directory)
    except ValueError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url.format(**release)) as src, open(part, "wb") as out:
        while chunk := src.read(1 << 20):
            out.write(chunk)
    part.replace(path)
    try:
        return check(release, directory)
    except ValueError:
        path.unlink()
        raise


def scheme_name(release, scheme):
    return "%s-%s.gguf" % (release["slug"], scheme)


def _base(name):
    return name.rsplit(".", 2)[-2] if name.count(".") else name


def write_scheme(release, source, out, scheme):
    """Write the release (the file at source) with every class's product weights in scheme
    and every other tensor as released; the F16 weights are widened to F32 first. Returns out."""
    classes = CLASSES[release["kind"]]
    by_base = {b: c for c, bases in classes.items() for b in bases}
    r = gguf.GGUFReader(str(source))
    arch = r.fields["general.architecture"].contents()
    tensors = []
    for t in r.tensors:
        cls = by_base.get(_base(t.name)) if t.name.endswith(".weight") and len(t.shape) == 2 else None
        if cls is None:
            tensors.append((t.name, np.asarray(t.data), t.tensor_type))
            continue
        if t.tensor_type not in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
            raise ValueError("%s is %s: only an F16 or F32 release is widened exactly" % (t.name, t.tensor_type.name))
        data, raw_dtype, _ = synthetic.encode(np.asarray(t.data, np.float32), scheme)
        tensors.append((t.name, data, raw_dtype))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out), arch)
    for f in r.fields.values():
        if f.name.startswith(SKIP_KEYS):
            continue
        sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(f.name, f.contents(), f.types[0], sub)
    for c in classes:
        w.add_string("eaw.quant." + c, scheme)
    for key in ("slug", "repo", "revision", "file", "sha256"):
        w.add_string("eaw.released." + key, release[key])
    for name, data, raw_dtype in tensors:
        if isinstance(raw_dtype, gguf.GGMLQuantizationType) and raw_dtype in (
                gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            raw_dtype = None                       # as released: the array's dtype says it
        w.add_tensor(name, data, raw_dtype=raw_dtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fetch", "check", "schemes"))
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent / "cache"))
    ap.add_argument("--scheme", action="append", choices=synthetic.SCHEMES,
                    help="a scheme to write (repeatable; default: every one)")
    a = ap.parse_args(argv)
    try:
        for rel in RELEASES:
            if a.what == "fetch":
                print(fetch(rel, a.dir))
            elif a.what == "check":
                print(check(rel, a.dir))
            else:
                source = check(rel, a.dir)
                for s in a.scheme or synthetic.SCHEMES:
                    print(write_scheme(rel, source, Path(a.dir) / scheme_name(rel, s), s))
    except (ValueError, OSError) as err:
        print("released.py: %s" % err, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
