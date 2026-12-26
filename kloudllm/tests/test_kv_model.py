"""KV cost per token and what is read from a checkpoint's config.json."""

from __future__ import annotations

from kloudllm.kv_model import kv_bytes_per_token
from kloudllm.types import GB, Dtype, ModelMetadata


def _meta(**kw) -> ModelMetadata:
    base = dict(
        model_id="test/model", n_layers=40, n_kv_heads=8, head_dim=128,
        weight_dtype=Dtype.NVFP4, weight_bytes=20 * GB, native_ctx=131072,
    )
    base.update(kw)
    return ModelMetadata(**base)


def test_mla_kv_is_an_order_smaller_than_mha():
    mha = kv_bytes_per_token(_meta(n_layers=47, n_kv_heads=20), Dtype.FP8)
    mla = kv_bytes_per_token(_meta(n_layers=47, n_kv_heads=20, kv_latent_dim=576), Dtype.FP8)
    assert mla * 5 < mha, f"MLA {mla} should be well below MHA {mha}"


def test_sliding_window_layers_cost_per_sequence_not_per_token():
    from kloudllm.kv_model import sliding_bytes_per_sequence

    md = _meta(n_layers=5, n_kv_heads=8, head_dim=256,
               sliding_layers=25, sliding_window=1024)
    per_seq = sliding_bytes_per_sequence(md, Dtype.FP8)
    assert per_seq == 25 * 2 * 8 * 256 * 1024

    assert sliding_bytes_per_sequence(_meta(), Dtype.FP8) == 0


def test_sliding_layers_are_read_from_the_config():
    from kloudllm import model_metadata

    assert model_metadata._count_sliding_layers({
        "layer_types": ["sliding_attention"] * 25 + ["full_attention"] * 5,
        "sliding_window": 1024,
    }) == (25, 1024)
    assert model_metadata._count_sliding_layers(
        {"layer_types": ["sliding_attention"] * 25}
    ) == (0, 0)


def test_a_hybrid_written_as_a_stride_is_a_hybrid():
    """A stride counts only alongside linear-attention keys."""
    from kloudllm import model_metadata

    stride = {
        "num_hidden_layers": 48, "full_attention_interval": 4,
        "linear_key_head_dim": 128, "num_key_value_heads": 2, "head_dim": 256,
    }
    assert model_metadata._count_kv_bearing_layers(stride) == 12
    assert model_metadata._count_kv_bearing_layers(
        {"num_hidden_layers": 48, "full_attention_interval": 4}
    ) == 48


def test_an_encoder_decoder_config_is_read():
    """Whisper-style configs: decoder keys."""
    from kloudllm import model_metadata

    cfg = {
        "architectures": ["WhisperForConditionalGeneration"],
        "d_model": 1280, "decoder_attention_heads": 20, "decoder_layers": 32,
        "encoder_attention_heads": 20, "encoder_layers": 32,
        "max_source_positions": 1500, "max_target_positions": 448,
        "torch_dtype": "float16", "vocab_size": 51866,
    }
    assert model_metadata._resolve_native_ctx(cfg) == 448
    assert model_metadata._resolve_head_dim(cfg) == 64
    assert model_metadata._resolve_kv_heads(cfg) == 20
    assert model_metadata._count_kv_bearing_layers(cfg) == 32

    plain = {"hidden_size": 4096, "num_attention_heads": 32,
             "num_hidden_layers": 40, "max_position_embeddings": 131072}
    assert model_metadata._resolve_native_ctx(plain) == 131072
    assert model_metadata._resolve_head_dim(plain) == 128


def test_kv_bearing_layers_drive_cost():
    full = kv_bytes_per_token(_meta(n_layers=40), Dtype.FP8)
    hybrid = kv_bytes_per_token(_meta(n_layers=10), Dtype.FP8)
    assert hybrid * 4 == full


def test_fp8_kv_halves_bf16():
    assert (kv_bytes_per_token(_meta(), Dtype.FP8) * 2
            == kv_bytes_per_token(_meta(), Dtype.BF16))
