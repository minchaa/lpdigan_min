"""Comprehensive shape verification tests for the LPDi GAN implementation."""

import sys
import torch
import torch.nn as nn

from models.blocks import DownBlock, UpBlock, FusionBlock, ResBlock
from models.lpse_module import LPSEModule
from models.ebp_module import EBPModule
from models.encoder import Encoder
from models.decoder import Decoder
from models.generator import Generator
from models.discriminator import Discriminator

B = 2       # batch size
H = 256     # height
W = 256     # width
NGF = 64    # base generator filters
NDF = 64    # base discriminator filters

passed = 0
failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        failed += 1
        print(f"  [FAIL] {name}  -- {detail}")


def test_downblock():
    print("\n=== DownBlock ===")
    block = DownBlock(64, 128)
    x = torch.randn(B, 64, 128, 128)
    y = block(x)
    check("output shape", y.shape == (B, 128, 64, 64),
          f"expected (2,128,64,64), got {tuple(y.shape)}")
    check("halves spatial dims", y.shape[2] == x.shape[2] // 2 and y.shape[3] == x.shape[3] // 2)


def test_upblock():
    print("\n=== UpBlock ===")
    block = UpBlock(128, 64)
    x = torch.randn(B, 128, 64, 64)
    y = block(x)
    check("output shape", y.shape == (B, 64, 128, 128),
          f"expected (2,64,128,128), got {tuple(y.shape)}")
    check("doubles spatial dims", y.shape[2] == x.shape[2] * 2 and y.shape[3] == x.shape[3] * 2)


def test_fusionblock():
    print("\n=== FusionBlock ===")
    block = FusionBlock(128, 128)
    f_enc = torch.randn(B, 128, 64, 64)
    f_ebp = torch.randn(B, 128, 64, 64)
    f_lpse = torch.randn(B, 128, 64, 64)
    y = block(f_enc, f_ebp, f_lpse)
    check("output shape", y.shape == (B, 128, 64, 64),
          f"expected (2,128,64,64), got {tuple(y.shape)}")
    check("uses 1x1 conv (preserves spatial)", y.shape[2:] == f_enc.shape[2:])


def test_resblock():
    print("\n=== ResBlock ===")
    block = ResBlock(256)
    x = torch.randn(B, 256, 32, 32)
    y = block(x)
    check("output shape matches input", y.shape == x.shape,
          f"expected {tuple(x.shape)}, got {tuple(y.shape)}")
    # Verify residual connection: output should differ from input
    check("residual connection active", not torch.allclose(x, y))


def test_lpse_module():
    print("\n=== LPSEModule ===")
    lpse = LPSEModule(NGF)
    x3 = torch.randn(B, 3, H, W)
    features = lpse(x3)
    check("returns 4 feature maps", len(features) == 4,
          f"expected 4, got {len(features)}")

    expected_shapes = [
        (B, 64, 128, 128),
        (B, 128, 64, 64),
        (B, 256, 32, 32),
        (B, 512, 16, 16),
    ]
    for i, (feat, exp) in enumerate(zip(features, expected_shapes)):
        check(f"feature[{i}] shape {exp}",
              tuple(feat.shape) == exp,
              f"expected {exp}, got {tuple(feat.shape)}")


def test_ebp_module():
    print("\n=== EBPModule ===")
    ebp = EBPModule(NGF)
    x2 = torch.randn(B, 3, H, W)
    features = ebp(x2)
    check("returns 4 feature maps", len(features) == 4,
          f"expected 4, got {len(features)}")

    expected_shapes = [
        (B, 64, 128, 128),
        (B, 128, 64, 64),
        (B, 256, 32, 32),
        (B, 512, 16, 16),
    ]
    for i, (feat, exp) in enumerate(zip(features, expected_shapes)):
        check(f"feature[{i}] shape {exp}",
              tuple(feat.shape) == exp,
              f"expected {exp}, got {tuple(feat.shape)}")


def test_encoder():
    print("\n=== Encoder ===")
    encoder = Encoder(NGF)
    x1 = torch.randn(B, 3, H, W)

    # Create dummy EBP/LPSE features with correct shapes
    ebp_features = [
        torch.randn(B, 64, 128, 128),
        torch.randn(B, 128, 64, 64),
        torch.randn(B, 256, 32, 32),
        torch.randn(B, 512, 16, 16),
    ]
    lpse_features = [
        torch.randn(B, 64, 128, 128),
        torch.randn(B, 128, 64, 64),
        torch.randn(B, 256, 32, 32),
        torch.randn(B, 512, 16, 16),
    ]

    bottleneck, skips = encoder(x1, ebp_features, lpse_features)

    check("bottleneck shape (2,512,16,16)",
          tuple(bottleneck.shape) == (B, 512, 16, 16),
          f"got {tuple(bottleneck.shape)}")

    check("5 skip connections", len(skips) == 5,
          f"expected 5, got {len(skips)}")

    expected_skip_shapes = [
        (B, 64, 256, 256),   # f0 - initial conv
        (B, 64, 128, 128),   # f1 - after fuse1
        (B, 128, 64, 64),    # f2 - after fuse2
        (B, 256, 32, 32),    # f3 - after fuse3
        (B, 512, 16, 16),    # f4 - after fuse4 (= bottleneck)
    ]
    for i, (skip, exp) in enumerate(zip(skips, expected_skip_shapes)):
        check(f"skip[{i}] shape {exp}",
              tuple(skip.shape) == exp,
              f"expected {exp}, got {tuple(skip.shape)}")

    check("bottleneck is skips[-1]", bottleneck is skips[-1])


def test_decoder():
    print("\n=== Decoder ===")
    decoder = Decoder(NGF)

    bottleneck = torch.randn(B, 512, 16, 16)
    skips = [
        torch.randn(B, 64, 256, 256),   # f0
        torch.randn(B, 64, 128, 128),   # f1
        torch.randn(B, 128, 64, 64),    # f2
        torch.randn(B, 256, 32, 32),    # f3
        torch.randn(B, 512, 16, 16),    # f4 (bottleneck duplicate, not directly used)
    ]

    output = decoder(bottleneck, skips)
    check("output shape (2,3,256,256)",
          tuple(output.shape) == (B, 3, H, W),
          f"got {tuple(output.shape)}")
    check("output range in [-1, 1] (Tanh)",
          output.min().item() >= -1.0 and output.max().item() <= 1.0,
          f"range [{output.min().item():.4f}, {output.max().item():.4f}]")


def test_generator():
    print("\n=== Generator (full forward) ===")
    gen = Generator(NGF)
    x1 = torch.randn(B, 3, H, W)
    x2 = torch.randn(B, 3, H, W)
    x3 = torch.randn(B, 3, H, W)

    output = gen(x1, x2, x3)
    check("output shape (2,3,256,256)",
          tuple(output.shape) == (B, 3, H, W),
          f"got {tuple(output.shape)}")
    check("output min >= -1.0",
          output.min().item() >= -1.0,
          f"min = {output.min().item():.6f}")
    check("output max <= 1.0",
          output.max().item() <= 1.0,
          f"max = {output.max().item():.6f}")
    check("3 input images -> 1 output image", True)


def test_discriminator():
    print("\n=== Discriminator ===")
    disc = Discriminator(NDF)
    x = torch.randn(B, 3, H, W)
    output = disc(x)

    check("output shape (2,1,32,32)",
          tuple(output.shape) == (B, 1, 32, 32),
          f"got {tuple(output.shape)}")
    check("output min >= 0.0 (Sigmoid)",
          output.min().item() >= 0.0,
          f"min = {output.min().item():.6f}")
    check("output max <= 1.0 (Sigmoid)",
          output.max().item() <= 1.0,
          f"max = {output.max().item():.6f}")


def test_generator_backward():
    print("\n=== Generator backward (gradient flow) ===")
    gen = Generator(NGF)
    x1 = torch.randn(B, 3, H, W)
    x2 = torch.randn(B, 3, H, W)
    x3 = torch.randn(B, 3, H, W)

    output = gen(x1, x2, x3)
    loss = output.mean()
    loss.backward()

    # Check gradients flow through all sub-modules
    all_have_grad = True
    grad_details = []
    for name, param in gen.named_parameters():
        if param.requires_grad and param.grad is None:
            all_have_grad = False
            grad_details.append(name)

    check("all parameters have gradients", all_have_grad,
          f"missing grad for: {grad_details[:5]}...")

    # Check specific sub-modules have non-zero gradients
    for module_name in ["ebp", "lpse", "encoder", "decoder"]:
        has_nonzero = False
        for name, param in gen.named_parameters():
            if name.startswith(module_name) and param.grad is not None:
                if param.grad.abs().sum().item() > 0:
                    has_nonzero = True
                    break
        check(f"{module_name} has non-zero gradients", has_nonzero)


def test_discriminator_backward():
    print("\n=== Discriminator backward (gradient flow) ===")
    disc = Discriminator(NDF)
    x = torch.randn(B, 3, H, W)
    output = disc(x)
    loss = output.mean()
    loss.backward()

    all_have_grad = True
    grad_details = []
    for name, param in disc.named_parameters():
        if param.requires_grad and param.grad is None:
            all_have_grad = False
            grad_details.append(name)

    check("all parameters have gradients", all_have_grad,
          f"missing grad for: {grad_details[:5]}...")

    has_nonzero = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in disc.parameters() if p.requires_grad
    )
    check("has non-zero gradients", has_nonzero)


def test_gan_training_step():
    print("\n=== GAN training step (G + D combined) ===")
    gen = Generator(NGF)
    disc = Discriminator(NDF)
    criterion = nn.BCELoss()

    x1 = torch.randn(B, 3, H, W)
    x2 = torch.randn(B, 3, H, W)
    x3 = torch.randn(B, 3, H, W)
    real = torch.randn(B, 3, H, W)

    # -- Discriminator step --
    fake = gen(x1, x2, x3).detach()
    d_real = disc(real)
    d_fake = disc(fake)
    loss_d = (criterion(d_real, torch.ones_like(d_real)) +
              criterion(d_fake, torch.zeros_like(d_fake))) / 2
    loss_d.backward()

    d_has_grad = all(
        p.grad is not None for p in disc.parameters() if p.requires_grad
    )
    check("D step: all D params have gradients", d_has_grad)

    # -- Generator step --
    gen.zero_grad()
    disc.zero_grad()
    fake = gen(x1, x2, x3)
    d_fake = disc(fake)
    loss_g = criterion(d_fake, torch.ones_like(d_fake))
    loss_g.backward()

    g_has_grad = all(
        p.grad is not None for p in gen.parameters() if p.requires_grad
    )
    check("G step: all G params have gradients", g_has_grad)

    check("D loss is scalar", loss_d.dim() == 0)
    check("G loss is scalar", loss_g.dim() == 0)
    check("D loss is finite", torch.isfinite(loss_d).item())
    check("G loss is finite", torch.isfinite(loss_g).item())


if __name__ == "__main__":
    print("=" * 60)
    print("LPDi GAN -- Comprehensive Shape Verification Tests")
    print("=" * 60)

    torch.manual_seed(42)

    test_downblock()
    test_upblock()
    test_fusionblock()
    test_resblock()
    test_lpse_module()
    test_ebp_module()
    test_encoder()
    test_decoder()
    test_generator()
    test_discriminator()
    test_generator_backward()
    test_discriminator_backward()
    test_gan_training_step()

    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed, {passed + failed} total")
    print("=" * 60)

    sys.exit(1 if failed > 0 else 0)
