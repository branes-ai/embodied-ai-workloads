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


def test_the_sweep_names_its_files_by_kind_shape_and_scheme(tmp_path, monkeypatch):
    # The sweep at one small shape: every scheme, and each class alone in each quantized one.
    monkeypatch.setattr(synthetic, "SWEEP", ((64, 4),))
    monkeypatch.setattr(synthetic, "PER_CLASS_D_MODEL", 64)
    assert synthetic.main(["sweep", "--dir", str(tmp_path)]) == 0
    quantized = synthetic.SCHEMES[1:]
    expected = set()
    for kind, classes in (("encoder", synthetic.ENCODER_CLASSES), ("decoder", synthetic.DECODER_CLASSES)):
        expected |= {"%s-d64.gguf" % kind} | {"%s-d64-%s.gguf" % (kind, s) for s in quantized}
        expected |= {"%s-d64-%s_%s.gguf" % (kind, c, s) for c in classes for s in quantized}
    assert {p.name for p in tmp_path.iterdir()} == expected
    assert len(expected) == 2 * 8 + (2 + 3) * 7


def test_the_full_sweep_has_every_shape_in_every_scheme_and_the_classes_at_d256():
    files = synthetic.sweep_files()
    assert len(files) == 2 * 3 * 8 + (2 + 3) * 7
    uniform = {(k, d, s["attn"]) for k, d, _, s in files if len(set(s.values())) == 1}
    assert uniform == {(k, d, s) for k in ("encoder", "decoder") for d, _ in synthetic.SWEEP for s in synthetic.SCHEMES}
    assert {d for _, d, _, s in files if len(set(s.values())) > 1} == {256}


def _type(tensors, name):
    return tensors[name].tensor_type.name.lower()


def test_each_weight_class_is_written_in_its_scheme_and_recorded(tmp_path):
    schemes = {"attn": "q8_0", "ffn": "q4_k", "embd": "bf16"}
    keys, tensors = _read(synthetic.write_decoder(tmp_path / "d.gguf", 256, 4, schemes=schemes))
    assert {c: keys["eaw.quant." + c] for c in schemes} == schemes
    for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
        assert _type(tensors, "blk.0.%s.weight" % name) == "q8_0"
    for name in ("ffn_gate", "ffn_up", "ffn_down"):
        assert _type(tensors, "blk.0.%s.weight" % name) == "q4_k"
    assert _type(tensors, "token_embd.weight") == "bf16"
    for name in ("blk.0.attn_norm.weight", "blk.0.ffn_norm.weight", "output_norm.weight"):
        assert _type(tensors, name) == "f32"       # llama-quantize keeps the norms in f32
    keys, tensors = _read(synthetic.write_encoder(tmp_path / "e.gguf", 64, 4, schemes={"attn": "f16"}))
    assert (keys["eaw.quant.attn"], keys["eaw.quant.ffn"]) == ("f16", "f32")
    assert _type(tensors, "v.blk.0.attn_out.weight") == "f16"
    assert _type(tensors, "v.blk.0.attn_q.bias") == "f32" and _type(tensors, "v.blk.0.ffn_up.weight") == "f32"


@pytest.mark.parametrize("scheme,fallback", [("q4_k", "q5_0"), ("q6_k", "q8_0")])
def test_a_k_quant_falls_back_where_rows_are_not_whole_blocks_as_llama_quantize_does(tmp_path, scheme, fallback):
    # d_model 64: every weight has 64 inputs but ffn_down, whose 256 make one block.
    keys, tensors = _read(synthetic.write_decoder(tmp_path / "d.gguf", 64, 4, schemes={c: scheme for c in
                                                                                       synthetic.DECODER_CLASSES}))
    assert keys["eaw.quant.attn"] == scheme          # the scheme asked, not the fallback
    assert _type(tensors, "blk.0.ffn_down.weight") == scheme
    for name in ("blk.0.attn_q.weight", "blk.0.attn_output.weight", "blk.0.ffn_up.weight", "token_embd.weight"):
        assert _type(tensors, name) == fallback


@pytest.mark.parametrize("scheme", ["f16", "bf16", "q4_0", "q5_0", "q8_0", "q4_k", "q6_k"])
def test_a_quantized_weight_is_the_f32_weight_quantized(tmp_path, scheme):
    import kquants
    f32 = _read(synthetic.write_decoder(tmp_path / "a.gguf", 256, 4))[1]["blk.0.ffn_up.weight"]
    q = _read(synthetic.write_decoder(tmp_path / "b.gguf", 256, 4, schemes={"ffn": scheme}))[1]["blk.0.ffn_up.weight"]
    w = np.asarray(f32.data, np.float32)
    qtype = gguf.GGMLQuantizationType[scheme.upper()]
    expected = kquants.quantize(w, scheme) if scheme in synthetic.FALLBACK else gguf.quants.quantize(w, qtype)
    assert np.asarray(q.data).tobytes() == np.ascontiguousarray(expected).tobytes()
    back = gguf.quants.dequantize(np.asarray(q.data), qtype)
    assert np.linalg.norm(back - w) / np.linalg.norm(w) < 0.1


def test_scheme_file_names_mark_the_classes_not_in_f32():
    assert synthetic.encoder_name(256, 8, 1024, 1) == "encoder-d256-h8.gguf"
    assert synthetic.encoder_name(64, 4, 256, 3) == "encoder-d64-h4-l3.gguf"
    f32 = {"attn": "f32", "ffn": "f32", "embd": "f32"}
    assert synthetic.decoder_name(256, 4, 4, 768, 1, 1024, f32) == "decoder-d256.gguf"
    assert synthetic.decoder_name(256, 4, 4, 768, 1, 1024, dict.fromkeys(f32, "q4_k")) == "decoder-d256-q4_k.gguf"
    assert synthetic.decoder_name(256, 4, 4, 768, 1, 1024, dict(f32, attn="q4_k")) == "decoder-d256-attn_q4_k.gguf"
    assert (synthetic.decoder_name(256, 4, 4, 768, 1, 1024, {"attn": "q8_0", "ffn": "q4_k", "embd": "q4_k"})
            == "decoder-d256-attn_q8_0-ffn_q4_k-embd_q4_k.gguf")
    assert synthetic.encoder_name(384, 6, 1536, 1, {"attn": "f32", "ffn": "q6_k"}) == "encoder-d384-ffn_q6_k.gguf"


@pytest.mark.parametrize("schemes,match", [({"embd": "q8_0"}, "no weight class embd"),
                                           ({"scheme": "q8_0"}, "no weight class scheme"),
                                           ({"attn": "q3_k"}, "not one of synapse's schemes")])
def test_a_class_or_scheme_synapse_has_not_is_refused(tmp_path, schemes, match):
    with pytest.raises(ValueError, match=match):
        synthetic.write_encoder(tmp_path / "e.gguf", 64, 4, schemes=schemes)
    assert not (tmp_path / "e.gguf").exists()


def test_a_scheme_whose_blocks_do_not_fit_the_rows_is_refused_before_the_file_is_touched(tmp_path):
    with pytest.raises(ValueError, match="cannot be q8_0, whose blocks are 32"):
        synthetic.write_encoder(tmp_path / "e.gguf", 48, 4, schemes={"attn": "q8_0"})
    assert not (tmp_path / "e.gguf").exists()


def test_the_command_line_sets_every_class_then_one(tmp_path):
    out = tmp_path / "d.gguf"
    assert synthetic.main(["decoder", "--d-model", "256", "--heads", "4", "--scheme", "q8_0", "--embd", "f16",
                           "--out", str(out)]) == 0
    keys = _read(out)[0]
    assert (keys["eaw.quant.attn"], keys["eaw.quant.ffn"], keys["eaw.quant.embd"]) == ("q8_0", "q8_0", "f16")


@pytest.mark.parametrize("seed", [-1, 2 ** 32])
def test_a_seed_the_file_cannot_record_is_refused_before_the_file_is_touched(tmp_path, seed):
    path = tmp_path / "e.gguf"
    path.write_bytes(b"an earlier model")
    with pytest.raises(ValueError):
        synthetic.write_encoder(path, 32, 4, seed=seed)
    assert path.read_bytes() == b"an earlier model"


DECODER = ("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
           "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")


def test_a_decoder_file_is_a_llama_model_synapse_builds(tmp_path):
    path = synthetic.write_decoder(tmp_path / "d.gguf", 64, 4, kv_heads=2, layers=2, vocab=100, seed=5)
    keys, tensors = _read(path)
    assert keys["general.architecture"] == "llama"
    assert keys["llama.embedding_length"] == 64
    assert keys["llama.attention.head_count"] == 4
    assert keys["llama.attention.head_count_kv"] == 2
    assert keys["llama.feed_forward_length"] == 256      # 8/3 d_model, up to a multiple of 256
    assert keys["llama.block_count"] == 2
    assert keys["eaw.synthetic.seed"] == 5
    assert set(tensors) == ({"blk.%d.%s" % (l, n) for l in range(2) for n in DECODER}
                            | {"token_embd.weight", "output_norm.weight"})   # output tied to token_embd
    assert list(tensors["token_embd.weight"].shape) == [64, 100]
    assert list(tensors["blk.0.attn_k.weight"].shape) == [64, 32]   # 2 KV heads of 16
    assert list(tensors["blk.1.ffn_down.weight"].shape) == [256, 64]


def test_the_decoder_ffn_rounds_8_thirds_of_d_model_up_to_256():
    assert [synthetic.decoder_ffn(d) for d in (256, 384, 768)] == [768, 1024, 2048]


def test_token_embeddings_give_logits_of_unit_spread(tmp_path):
    # rms_norm(x) has an rms of 1, so a logit e . x has a standard deviation of about 1
    # when e's entries have variance 1/d_model: a next-token distribution, not one-hot.
    _, tensors = _read(synthetic.write_decoder(tmp_path / "d.gguf", 256, 4, vocab=2000))
    e = np.asarray(tensors["token_embd.weight"].data)
    assert abs(e.std() * np.sqrt(256) - 1) < 0.05


@pytest.mark.parametrize("args", [dict(kv_heads=3), dict(vocab=0), dict(heads=64)])
def test_a_shape_that_cannot_be_a_decoder_is_refused(tmp_path, args):
    kw = dict(d_model=64, heads=4)
    kw.update(args)
    with pytest.raises(ValueError):
        synthetic.write_decoder(tmp_path / "d.gguf", **kw)
    assert not (tmp_path / "d.gguf").exists()


def test_decoder_names_mark_what_differs_from_the_sweep():
    assert synthetic.decoder_name(256, 4, 4, 768, 1, synthetic.VOCAB) == "decoder-d256.gguf"
    assert synthetic.decoder_name(256, 4, 2, 768, 1, 32000) == "decoder-d256-kv2-v32000.gguf"
