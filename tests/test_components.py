"""Each component on its own."""

import pytest
import torch
from safetensors.torch import save_file

from vljepa.models.predictor import Predictor
from vljepa.models.projections import masked_mean_pool, normalize
from vljepa.models.query_encoder import QueryEncoder
from vljepa.models.text_decoder import PrefixDecoder
from vljepa.models.text_encoder import TextEncoder
from vljepa.models.vision_encoder import VisionEncoder
from vljepa.utils.checkpoint_manager import Provenance

F32 = torch.float32


@pytest.fixture
def predictor(ckpt):
    return Predictor.load(ckpt, F32, "sdpa")


def inputs(batch=1, visual=6, query=4):
    g = torch.Generator().manual_seed(0)
    return (torch.randn(batch, visual, 48, generator=g), torch.randn(batch, query, 32, generator=g),
            torch.ones(batch, query, dtype=torch.bool))


# --- X-Encoder
def test_vision_encoder_keeps_every_token(ckpt):
    enc = VisionEncoder.load(ckpt, F32, "sdpa")
    out = enc(torch.randn(1, 4, 3, 32, 32))
    assert out.shape == (1, 2 * 2 * 2, 48) and enc.num_tokens(4, 32) == 8
    assert not any(p.requires_grad for p in enc.parameters())
    assert not any("predictor" in n for n, _ in enc.named_parameters())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("attention", ["sdpa", "eager"])
def test_shared_positions_do_not_change_the_output(ckpt, dtype, attention):
    enc = VisionEncoder.load(ckpt, dtype, attention)
    for frames, size in ((4, 32), (2, 32), (8, 32), (4, 32)):
        pixels = torch.randn(2, frames, 3, size, size)
        enc.share_positions(True)
        shared = enc(pixels)
        enc.share_positions(False)
        assert torch.equal(shared, enc(pixels))


def test_vision_encoder_rejects_odd_frame_count(ckpt):
    with pytest.raises(ValueError, match="multiple of 2"):
        VisionEncoder.load(ckpt, F32, "sdpa")(torch.randn(1, 3, 3, 32, 32))


# --- query encoder
def test_query_padding_and_mask(ckpt):
    enc = QueryEncoder.load(ckpt, F32)
    embeds, mask = enc(["abc", "abcdef", None])
    assert embeds.shape == (3, 7, 32)  # BOS + 6 bytes
    assert mask.sum(1).tolist() == [4, 7, 0]
    assert mask[0].tolist() == [True] * 4 + [False] * 3  # right padding


def test_query_free_batch_has_no_query_tokens(ckpt):
    embeds, mask = QueryEncoder.load(ckpt, F32)([None, ""])
    assert embeds.shape == (2, 0, 32) and mask.shape == (2, 0)


def test_query_is_truncated_at_512_and_can_pad_to_512(ckpt):
    enc = QueryEncoder.load(ckpt, F32)
    assert enc(["x" * 2000])[1].shape == (1, 512)
    enc.pad_to_max = True
    assert enc(["x"])[1].shape == (1, 512) and enc(["x"])[1].sum() == 2


# --- predictor
def test_predictor_attends_in_both_directions(predictor):
    """Perturbing the last query token must change the first visual position, and the reverse."""
    visual, query, mask = inputs()
    captured = []
    predictor.norm.register_forward_hook(lambda m, i, o: captured.append(o.detach().clone()))
    predictor(visual, query, mask)
    changed_query = query.clone()
    changed_query[:, -1] += 5
    predictor(visual, changed_query, mask)
    changed_visual = visual.clone()
    changed_visual[:, 0] += 5
    predictor(changed_visual, query, mask)
    base, after_query, after_visual = captured
    assert not torch.allclose(base[:, 0], after_query[:, 0], atol=1e-6)  # fails under a causal mask
    assert not torch.allclose(base[:, -1], after_visual[:, -1], atol=1e-6)


def test_bidirectionality_test_would_catch_a_causal_predictor(predictor):
    for layer in predictor.layers:
        layer.self_attn.is_causal = True
    with pytest.raises(AssertionError):
        test_predictor_attends_in_both_directions(predictor)


def test_attention_mask_semantics():
    valid = torch.tensor([[True, True, False]])
    m = Predictor.attention_mask(valid)
    assert m.shape == (1, 1, 3, 3)
    assert m[0, 0].tolist() == [[True, True, False]] * 3
    assert Predictor.attention_mask(torch.ones(2, 5, dtype=torch.bool)) is None


def test_padding_content_and_amount_do_not_matter(predictor):
    visual, query, mask = inputs()
    base = predictor(visual, query, mask)
    for garbage in (0.0, 100.0):
        padded = torch.cat([query, torch.full((1, 5, 32), garbage)], 1)
        padded_mask = torch.cat([mask, torch.zeros(1, 5, dtype=torch.bool)], 1)
        torch.testing.assert_close(predictor(visual, padded, padded_mask), base, atol=1e-5, rtol=1e-4)


def test_position_matters(predictor):
    visual, query, mask = inputs()
    swapped = visual.flip(1)
    assert not torch.allclose(predictor(visual, query, mask), predictor(swapped, query, mask), atol=1e-6)


def test_predictor_output_dim_and_query_free(predictor):
    visual, _, _ = inputs(batch=2)
    empty = torch.zeros(2, 0, 32), torch.zeros(2, 0, dtype=torch.bool)
    assert predictor(visual, *empty).shape == (2, 24)


def test_rotary_tables_stay_float32_in_half_precision(ckpt):
    p = Predictor.load(ckpt, torch.float16, "sdpa")
    assert p.rotary.inv_freq.dtype == F32
    assert {q.dtype for q in p.parameters()} == {torch.float16}


def test_paper_init_takes_the_last_llama_layers(cfg, ckpt):
    """Write a fake Llama file whose layer i is filled with the value i, then check which ones load."""
    from transformers import LlamaConfig, LlamaForCausalLM
    model = LlamaForCausalLM(LlamaConfig(**ckpt.backbone_config("llama"), tie_word_embeddings=True))
    state = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue
        layer = int(k.split(".")[2]) if ".layers." in k else 99
        state[k] = torch.full_like(v, float(layer))
    path = ckpt.backbone_dir("llama")
    path.mkdir(parents=True)
    save_file(state, path / "model.safetensors")
    assert ckpt.source("predictor").provenance is Provenance.UNTRAINED_INIT
    p = Predictor.load(ckpt, F32, "sdpa")
    assert [float(l.mlp.up_proj.weight[0, 0]) for l in p.layers] == [3.0, 4.0]  # last 2 of 5
    assert float(p.norm.weight[0]) == 99.0
    assert not ckpt.source("predictor").provenance.trained  # projections are still random


# --- pooling / projection
def test_pooling_ignores_padding():
    h = torch.tensor([[[1.0], [3.0], [1000.0]]])
    assert masked_mean_pool(h, torch.tensor([[True, True, False]])).item() == 2.0


def test_pooling_does_not_overflow_float16():
    h = torch.full((1, 2048, 1), 100.0, dtype=torch.float16)  # the plain sum exceeds 65504
    assert masked_mean_pool(h, torch.ones(1, 2048, dtype=torch.bool)).item() == 100.0


# --- Y-Encoder
def test_text_encoder_shape_and_padding(ckpt):
    enc = TextEncoder.load(ckpt, F32, "sdpa")
    both, alone = normalize(enc(["cat", "a longer sentence"])), normalize(enc(["cat"]))
    assert both.shape == (2, 24)
    torch.testing.assert_close(both[:1], alone, atol=1e-5, rtol=1e-4)


# --- Y-Decoder
def test_decoder_returns_text_per_embedding(ckpt):
    dec = PrefixDecoder.load(ckpt, F32, "sdpa")
    out = dec.generate(normalize(torch.randn(3, 24)), 4)
    assert len(out) == 3 and all(isinstance(t, str) for t in out)


def test_paper_init_loads_embeddinggemma_backbone(ckpt):
    from transformers import Gemma3TextConfig, Gemma3TextModel
    torch.manual_seed(1)
    reference = Gemma3TextModel(Gemma3TextConfig(**ckpt.backbone_config("text_encoder")))
    path = ckpt.backbone_dir("text_encoder")
    path.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in reference.state_dict().items()}, path / "model.safetensors")
    enc = TextEncoder.load(ckpt, F32, "sdpa")
    assert ckpt.source("text_encoder").provenance is Provenance.UNTRAINED_INIT
    ids, mask = enc.tokenizer(["hello", "hi"])
    ours = enc.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
    torch.testing.assert_close(ours, reference.eval()(input_ids=ids, attention_mask=mask).last_hidden_state)
