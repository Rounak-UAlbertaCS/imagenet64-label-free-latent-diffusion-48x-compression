"""CPU tests on random data. No download, no GPU."""
import torch

from latent64 import losses
from latent64.autoencoder import Decoder, Discriminator, Encoder
from latent64.edm import edm_loss
from latent64.features import FEATURES, GLOBAL, QUARTER, mirror, quarter_average
from latent64.generate import generate
from latent64.planner import follow, painter, plan, region_model, scene_model
from latent64.prepare import fit_pca, normalisation
from latent64.train_planner import train
from latent64.utils import cosine_lr

SMALL = dict(width=32, depth=1)


def size(model):
    return sum(p.numel() for p in model.parameters())


def test_autoencoder_shapes_and_size():
    encoder, decoder = Encoder(), Decoder()
    z = encoder(torch.zeros(1, 3, 64, 64))
    assert z.shape == (1, 4, 8, 8) and z.numel() * 48 == 3 * 64 * 64
    assert decoder(z).shape == (1, 3, 64, 64)
    assert size(decoder) * 2 <= 25e6        # 25 MB at 16-bit


def test_losses_give_finite_gradients():
    decoder, x = Decoder((32, 32, 32, 32), (1, 1, 1, 1)), torch.rand(4, 3, 64, 64) * 2 - 1
    z = torch.rand(4, 4, 8, 8, requires_grad=True)
    features = [torch.randn(4, 384, 8, 8) for _ in range(4)]
    y = decoder(losses.add_latent_noise(z, 0.5, 0.16))
    loss = losses.scale_consistency(decoder, z, x) + losses.latent_statistics(z) - Discriminator()(losses.augment(y), features).mean()
    loss = loss + losses.meaning_alignment(torch.nn.Conv2d(4, 384, 1)(z), features[-1])
    loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_mirror_matches_a_mirrored_image():
    patches = torch.randn(2, 14, 14, QUARTER)
    a, b = quarter_average(patches.flatten(1, 2)), quarter_average(patches.flip(2).flatten(1, 2))
    summary = torch.randn(2, GLOBAL)
    f, g = torch.cat([summary, a.flatten(1)], 1), torch.cat([summary, b.flatten(1)], 1)
    assert torch.allclose(mirror(f), g, atol=1e-6) and torch.equal(mirror(mirror(f)), f)


def test_each_region_reaches_only_its_own_corner():
    layer = painter(32, 1).net.conv_in
    torch.nn.init.normal_(layer.project[2].weight)
    embedding, x = layer._embedding[0], torch.zeros(1, 4, 8, 8)
    a = torch.zeros(1, FEATURES)
    b = a.clone()
    b[:, GLOBAL:GLOBAL + QUARTER] = 1       # change the top left region only
    embedding.plan = a
    first = layer(x)
    embedding.plan = b
    change = (layer(x) - first).abs().sum(1)[0]
    assert change[:4, :4].min() > 0 and change[5:, :].max() == 0 and change[:, 5:].max() == 0


def test_painter_starts_without_using_the_plan_then_learns_to():
    model, x = painter(32, 1), torch.randn(2, 4, 8, 8)
    edm = follow(model, torch.randn(2, FEATURES))
    assert torch.allclose(edm(x, torch.tensor(1.0)), follow(model, None)(x, torch.tensor(1.0)))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(3):
        model.net.embed.plan = torch.randn(2, FEATURES)
        opt.zero_grad()
        edm_loss(model, x).backward()
        opt.step()
    plans = torch.randn(2, 2, FEATURES)
    assert not torch.allclose(follow(model, plans[0])(x, torch.tensor(1.0)), follow(model, plans[1])(x, torch.tensor(1.0)))


def test_planner_trains_and_plans():
    scene, regions = scene_model(**SMALL), region_model(**SMALL)
    f = torch.randn(8, FEATURES) * 0.5
    scene = train(scene, lambda: (f[:, :GLOBAL], None), 2)
    regions = train(regions, lambda: (f[:, GLOBAL:], f[:, :GLOBAL]), 2)
    p = plan(scene, regions, 3, torch.Generator().manual_seed(0), "cpu", steps=3)
    assert p.shape == (3, FEATURES) and torch.isfinite(p).all()


def test_generation_is_repeatable():
    torch.manual_seed(0)
    parts = scene_model(**SMALL).eval(), region_model(**SMALL).eval(), painter(32, 1).eval(), 1.0, Decoder((32,) * 4, (1,) * 4).eval()
    a, b = [generate(2, *parts, torch.Generator().manual_seed(1), "cpu", guide=painter(32, 1).eval(), weight=1.0, steps=3) for _ in range(2)]
    assert a.shape == (2, 3, 64, 64) and a.dtype == torch.uint8 and torch.equal(a, b)


def test_pca_normalisation_and_learning_rate():
    q = torch.randn(500, 96)
    mean, directions = fit_pca(q)
    assert mean.shape == (96,) and torch.allclose(directions.T @ directions, torch.eye(QUARTER), atol=1e-4)
    m, s = normalisation(torch.randn(100, FEATURES))
    assert torch.equal(m[GLOBAL:GLOBAL + QUARTER], m[-QUARTER:]) and (s > 0).all()
    assert abs(cosine_lr(300_000, 300_000, 2e-4, 5000, 150_000, floor=4e-5) - 4e-5) < 1e-12
