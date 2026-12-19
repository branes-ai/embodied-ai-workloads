"""models/synthetic.py: the transformer's synthetic GGUF files, read back with GGUF's own reader."""

import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
import synthetic  # noqa: E402

BLOCK = ("ln1.weight", "ln1.bias", "attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_k.bias",
         "attn_v.weight", "attn_v.bias", "attn_out.weight", "attn_out.bias", "ln2.weight", "ln2.bias",
         "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias")


def _read(path):
    r = gguf.GGUFReader(str(path))
    keys = {f.name: f.contents() for f in r.fields.values()}
    tensors = {t.name: t for t in r.tensors}
    return keys, tensors


def test_an_encoder_file_holds_its_shape_and_every_block_tensor(tmp_path):
    path = synthetic.write_encoder(tmp_path / "e.gguf", 32, 4, layers=2, seed=3)
    keys, tensors = _read(path)
    assert keys["general.architecture"] == "eaw.encoder"
    assert keys["eaw.encoder.embedding_length"] == 32
    assert keys["eaw.encoder.attention.head_count"] == 4
    assert keys["eaw.encoder.feed_forward_length"] == 128   # 4 d_model by default
    assert keys["eaw.encoder.block_count"] == 2
    assert keys["eaw.synthetic.seed"] == 3
    assert keys["eaw.synthetic.writer"].startswith("gguf-py ")
    assert set(tensors) == {"v.blk.%d.%s" % (l, n) for l in range(2) for n in BLOCK}


def test_weights_are_stored_outputs_by_inputs_as_synapse_binds_them(tmp_path):
    # GGUF's ne[0] is the innermost (input) dimension: synapse's bind checks ne[0] == cols.
    _, tensors = _read(synthetic.write_encoder(tmp_path / "e.gguf", 32, 4, ffn=96))
    assert list(tensors["v.blk.0.ffn_up.weight"].shape) == [32, 96]     # 96 outputs of 32 inputs
    assert list(tensors["v.blk.0.ffn_down.weight"].shape) == [96, 32]
    assert list(tensors["v.blk.0.attn_q.weight"].shape) == [32, 32]
    assert tensors["v.blk.0.ffn_up.weight"].tensor_type == gguf.GGMLQuantizationType.F32


def test_weights_keep_a_product_at_its_input_scale(tmp_path):
    _, tensors = _read(synthetic.write_encoder(tmp_path / "e.gguf", 256, 4))
    w = np.asarray(tensors["v.blk.0.attn_q.weight"].data)
    assert np.abs(w).max() <= 1 / np.sqrt(256)
    assert abs(np.asarray(tensors["v.blk.0.ln1.weight"].data).mean() - 1) < 0.05


def test_one_seed_gives_the_same_weights_and_another_seed_others(tmp_path):
    a = _read(synthetic.write_encoder(tmp_path / "a.gguf", 32, 4, seed=1))[1]
    b = _read(synthetic.write_encoder(tmp_path / "b.gguf", 32, 4, seed=1))[1]
    c = _read(synthetic.write_encoder(tmp_path / "c.gguf", 32, 4, seed=2))[1]
    name = "v.blk.0.attn_v.weight"
    assert np.array_equal(a[name].data, b[name].data)
    assert not np.array_equal(a[name].data, c[name].data)


@pytest.mark.parametrize("args", [(30, 4), (0, 1), (32, 0)])
def test_a_shape_that_cannot_be_an_encoder_is_refused(tmp_path, args):
    with pytest.raises(ValueError):
        synthetic.write_encoder(tmp_path / "e.gguf", *args)
    assert not (tmp_path / "e.gguf").exists()


def test_the_sweep_names_its_files_by_d_model(tmp_path):
    assert synthetic.main(["sweep", "--dir", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "encoder-d256.gguf", "encoder-d384.gguf", "encoder-d768.gguf"]
    assert synthetic.encoder_name(256, 8, 1024, 1) == "encoder-d256-h8.gguf"
    assert synthetic.encoder_name(64, 4, 256, 3) == "encoder-d64-h4-l3.gguf"


@pytest.mark.parametrize("seed", [-1, 2 ** 32])
def test_a_seed_the_file_cannot_record_is_refused_before_the_file_is_touched(tmp_path, seed):
    path = tmp_path / "e.gguf"
    path.write_bytes(b"an earlier model")
    with pytest.raises(ValueError):
        synthetic.write_encoder(path, 32, 4, seed=seed)
    assert path.read_bytes() == b"an earlier model"
