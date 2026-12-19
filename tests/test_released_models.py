"""models/released.py: pinned downloads, and released models written in each scheme."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
import released  # noqa: E402

T = gguf.GGMLQuantizationType


def _pin(tmp_path, content=b"weights" * 1000, **extra):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    (src / "model.gguf").write_bytes(content)
    rel = {"slug": "tiny", "kind": "decoder", "repo": "org/tiny", "revision": "0" * 40, "file": "model.gguf",
           "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    rel.update(extra)
    return rel, "file://" + str(src) + "/{file}"


def test_a_pinned_file_is_downloaded_once_and_checked(tmp_path):
    rel, url = _pin(tmp_path)
    cache = tmp_path / "cache"
    assert released.fetch(rel, cache, url) == cache / "model.gguf"
    (tmp_path / "src" / "model.gguf").unlink()          # already there: no download
    assert released.fetch(rel, cache, url) == cache / "model.gguf"
    assert released.check(rel, cache) == cache / "model.gguf"


def test_a_download_that_is_not_the_pinned_file_is_removed(tmp_path):
    rel, url = _pin(tmp_path, sha256="f" * 64)
    with pytest.raises(ValueError, match="size or SHA-256 differs"):
        released.fetch(rel, tmp_path / "cache", url)
    assert list((tmp_path / "cache").iterdir()) == []


def test_check_refuses_a_missing_or_altered_file(tmp_path):
    rel, _ = _pin(tmp_path)
    with pytest.raises(ValueError, match="is not in"):
        released.check(rel, tmp_path)
    (tmp_path / "model.gguf").write_bytes(b"x" * rel["size"])
    with pytest.raises(ValueError, match="SHA-256"):
        released.check(rel, tmp_path)
    assert released.main(["check", "--dir", str(tmp_path / "empty")]) == 2


def _release(path, arch, tensors, keys=()):
    """A small 'release': tensors [(name, array)], F16 where the array is."""
    w = gguf.GGUFWriter(str(path), arch)
    for add, key, value in keys:
        getattr(w, add)(key, value)
    w.add_uint32("general.file_type", 1)
    for name, t in tensors:
        w.add_tensor(name, t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _read(path):
    r = gguf.GGUFReader(str(path))
    return {f.name: f.contents() for f in r.fields.values()}, {t.name: t for t in r.tensors}


RNG = np.random.default_rng(5)


def _w(rows, cols):
    return (RNG.standard_normal((rows, cols)) * 0.05).astype(np.float16)


DECODER = {"slug": "tiny-lm", "kind": "decoder", "repo": "org/tiny-lm", "revision": "a" * 40,
           "file": "tiny-lm-f16.gguf", "sha256": "b" * 64, "size": 0}
ENCODER = dict(DECODER, slug="tiny-mmproj", kind="encoder", file="mmproj-tiny-f16.gguf")


def _decoder_release(tmp_path):
    return _release(tmp_path / "lm.gguf", "llama", [
        ("token_embd.weight", _w(64, 256)), ("output.weight", _w(64, 256)),
        ("blk.0.attn_norm.weight", np.ones(256, np.float32)),
        ("blk.0.attn_q.weight", _w(256, 256)), ("blk.0.ffn_down.weight", _w(256, 512))],
        keys=[("add_uint32", "llama.block_count", 1), ("add_string", "general.name", "Tiny LM"),
              ("add_array", "tokenizer.ggml.tokens", ["<s>", "a", "b"]),
              ("add_uint32", "eaw.synthetic.seed", 9)])


@pytest.mark.parametrize("scheme", ["q8_0", "q4_k", "bf16"])
def test_a_scheme_keeps_the_release_and_quantizes_each_class(tmp_path, scheme):
    src = _decoder_release(tmp_path)
    out = released.write_scheme(DECODER, src, tmp_path / ("tiny-lm-%s.gguf" % scheme), scheme)
    keys, tensors = _read(out)
    assert keys["general.architecture"] == "llama" and keys["llama.block_count"] == 1
    assert keys["general.name"] == "Tiny LM" and keys["tokenizer.ggml.tokens"] == ["<s>", "a", "b"]
    assert "general.file_type" not in keys and "eaw.synthetic.seed" not in keys   # the release's, now wrong
    assert {k: keys["eaw.quant." + k] for k in ("attn", "ffn", "embd")} == dict.fromkeys(("attn", "ffn", "embd"), scheme)
    assert {k: keys["eaw.released." + k] for k in ("slug", "repo", "revision", "file", "sha256")} == {
        k: DECODER[k] for k in ("slug", "repo", "revision", "file", "sha256")}
    for name in ("token_embd.weight", "output.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight"):
        assert tensors[name].tensor_type.name.lower() == scheme, name     # the untied output too
    assert tensors["blk.0.attn_norm.weight"].tensor_type == T.F32
    src_q = {t.name: t for t in gguf.GGUFReader(str(src)).tensors}["blk.0.attn_q.weight"]
    widened = np.asarray(src_q.data, np.float32)
    data, _, _ = released.synthetic.encode(widened, scheme)
    assert np.asarray(tensors["blk.0.attn_q.weight"].data).tobytes() == np.ascontiguousarray(data).tobytes()


def test_the_f32_scheme_is_the_release_widened_exactly(tmp_path):
    src = _decoder_release(tmp_path)
    _, tensors = _read(released.write_scheme(DECODER, src, tmp_path / "f32.gguf", "f32"))
    for t in gguf.GGUFReader(str(src)).tensors:
        assert tensors[t.name].tensor_type == T.F32
        assert np.array_equal(np.asarray(tensors[t.name].data), np.asarray(t.data, np.float32))


def test_an_image_encoders_projector_is_a_class_and_its_patch_embedding_stays_as_released(tmp_path):
    patch = RNG.standard_normal((64, 3, 8, 8)).astype(np.float32)
    src = _release(tmp_path / "mmproj.gguf", "clip", [
        ("v.patch_embd.weight", patch), ("v.blk.0.attn_out.weight", _w(64, 256)),
        ("v.blk.0.ffn_up.weight", _w(256, 512)), ("v.blk.0.ln1.weight", np.ones(64, np.float32)),
        ("mm.model.fc.weight", _w(48, 1024))])
    keys, tensors = _read(released.write_scheme(ENCODER, src, tmp_path / "e.gguf", "q8_0"))
    assert {k: keys["eaw.quant." + k] for k in ("attn", "ffn", "proj")} == dict.fromkeys(("attn", "ffn", "proj"), "q8_0")
    for name in ("v.blk.0.attn_out.weight", "v.blk.0.ffn_up.weight", "mm.model.fc.weight"):
        assert tensors[name].tensor_type == T.Q8_0, name
    assert tensors["v.patch_embd.weight"].tensor_type == T.F32
    assert np.array_equal(np.asarray(tensors["v.patch_embd.weight"].data), patch)


def test_a_release_that_is_already_quantized_is_refused(tmp_path):
    q = gguf.quants.quantize(np.asarray(_w(64, 256), np.float32), T.Q8_0)
    w = gguf.GGUFWriter(str(tmp_path / "q.gguf"), "llama")
    w.add_tensor("blk.0.attn_q.weight", q, raw_dtype=T.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(ValueError, match="only an F16 or F32 release"):
        released.write_scheme(DECODER, tmp_path / "q.gguf", tmp_path / "out.gguf", "q4_0")
    assert not (tmp_path / "out.gguf").exists()


def test_the_pins_name_whole_revisions_and_hashes():
    for rel in released.RELEASES:
        assert len(rel["revision"]) == 40 and len(rel["sha256"]) == 64 and rel["size"] > 0
        assert rel["kind"] in released.CLASSES
