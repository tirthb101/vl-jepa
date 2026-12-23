import pytest
import torch

from vljepa.pipeline.selective_decoding import SelectiveDecoder, TemporalSmoother, ward_segments


def stream(*lengths, dim=16, noise=0.02):
    """Unit vectors: segment k points along axis k, plus a little noise."""
    g = torch.Generator().manual_seed(0)
    rows = [torch.eye(dim)[k] + noise * torch.randn(dim, generator=g) for k, n in enumerate(lengths) for _ in range(n)]
    return torch.nn.functional.normalize(torch.stack(rows), dim=-1)


def decode_points(cfg, x, selective=True):
    d = SelectiveDecoder(cfg, selective)
    return [i for i, e in enumerate(x) if d.step(float(i), e).decode]


@pytest.mark.parametrize("detector", ["variance", "cosine"])
def test_one_decode_per_segment(cfg, detector):
    cfg.streaming.detector = detector
    assert decode_points(cfg, stream(10, 8, 12)) == [0, 10, 18]


def test_always_mode_decodes_every_window(cfg):
    assert decode_points(cfg, stream(5, 5), selective=False) == list(range(10))


def test_min_interval_limits_rate(cfg):
    cfg.streaming.min_interval_s = 5
    points = decode_points(cfg, stream(2, 2, 2, 2, 2))
    assert all(b - a >= 5 for a, b in zip(points, points[1:]))


def test_new_segment_embedding_is_not_blended_with_the_old_one(cfg):
    x = stream(6, 6, noise=0.0)
    d = SelectiveDecoder(cfg, True)
    decisions = [d.step(float(i), e) for i, e in enumerate(x)]
    torch.testing.assert_close(decisions[6].embedding, x[6])


def test_smoothers():
    a, b = torch.eye(2)
    mean = TemporalSmoother("mean", window=2)
    mean.update(a)
    torch.testing.assert_close(mean.update(b), torch.tensor([0.7071, 0.7071]), atol=1e-4, rtol=0)
    ema = TemporalSmoother("ema", alpha=1.0)
    ema.update(a)
    torch.testing.assert_close(ema.update(b), b)


def test_ward_recovers_segments():
    segs = ward_segments(stream(10, 4, 7), 3)
    assert [(s.start, s.end) for s in segs] == [(0, 10), (10, 14), (14, 21)]
    assert segs[0].decode_index == 4
    assert len(ward_segments(stream(3), 10)) == 3
