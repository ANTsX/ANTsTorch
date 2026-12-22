"""Micro-benchmark of the pieces of AnalyticalGridSample on one device.

The label_* models spend ~88% of their MPS time in autograd backward, and
that backward is almost entirely AnalyticalGridSample.backward (one per
sampled metric image: 2 x (1 intensity + 16 label masks) per iteration).
This script times each step of that backward in isolation so the slow
piece can be identified:

  forward     grid_sample of a 1-channel image (what the forward does)
  roll_grad   _image_spatial_gradient: 6 torch.roll + stack (3 channels)
  sample3     grid_sample of the 3-channel gradient image
  reduce      sum(grad_out * sampled, dim=1) + movedim + scale
  backward    the whole AnalyticalGridSample forward+backward

Run once per MPS backend, e.g.

  ANTSTORCH_MPS_GRID_SAMPLE=auto  python3 tools/benchmarks/bench_analytical_grid_sample.py
  ANTSTORCH_MPS_GRID_SAMPLE=metal python3 tools/benchmarks/bench_analytical_grid_sample.py
"""

import argparse
import os
import time

import torch

from antstorch._torch_compat import grid_sample
from antstorch.syn.core.grid import AnalyticalGridSample, _image_spatial_gradient


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _time(fn, device, repeats):
    fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    _sync(device)
    return (time.perf_counter() - start) / repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--shape", type=int, nargs=3, default=[182, 218, 182],
                        help="volume shape (D H W); default is a full-resolution Mindboggle level")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    device = torch.device(args.device)
    D, H, W = args.shape
    torch.manual_seed(0)
    image = torch.rand(1, 1, D, H, W, device=device)
    base = torch.stack(torch.meshgrid(
        *[torch.linspace(-1, 1, n, device=device) for n in (D, H, W)], indexing="ij"), dim=-1)
    grid = (base.flip(-1) + 0.01 * torch.randn(1, D, H, W, 3, device=device)).contiguous()
    grad_out = torch.randn(1, 1, D, H, W, device=device)
    kw = dict(mode="bilinear", padding_mode="border", align_corners=True)

    grad_img = _image_spatial_gradient(image).view(1, 3, D, H, W).contiguous()
    sampled3 = grid_sample(grad_img, grid, **kw)

    def reduce():
        g = torch.sum(grad_out.unsqueeze(2) * sampled3.view(1, 1, 3, D, H, W), dim=1).movedim(1, -1)
        return g * torch.tensor([1.0, 1.0, 1.0], device=device)

    scale = torch.tensor([(W - 1) / 2.0, (H - 1) / 2.0, (D - 1) / 2.0], device=device)
    s6 = sampled3.view(1, 1, 3, D, H, W)
    prod6 = grad_out.unsqueeze(2) * s6
    summed = torch.sum(prod6, dim=1)

    def r_mul6():  # 6-D broadcast multiply only
        return grad_out.unsqueeze(2) * s6

    def r_sum6():  # 6-D sum over C only
        return torch.sum(prod6, dim=1)

    def r_movedim_scale():  # channel-last view times scale (strided input)
        return summed.movedim(1, -1) * scale

    def r_flat4():  # same math with 4-D tensors, scale applied channel-first
        n = D * H * W
        g = (grad_out.view(1, 1, 1, n) * sampled3.view(1, 1, 3, n)).sum(1)
        g = g * scale.view(1, 3, 1)
        return g.view(1, 3, D, H, W).movedim(1, -1)

    def r_flat4_contig():
        return r_flat4().contiguous()

    def r_permute_copy():  # cost of materializing channel-last alone
        return summed.movedim(1, -1).contiguous()

    grid_req = grid.clone().requires_grad_(True)

    def full():
        out = AnalyticalGridSample.apply(image, grid_req, "bilinear", "border", True)
        (g,) = torch.autograd.grad(out, grid_req, grad_out)
        return g

    rows = [
        ("forward (1 ch)", lambda: grid_sample(image, grid, **kw)),
        ("roll_grad", lambda: _image_spatial_gradient(image)),
        ("sample3 (3 ch)", lambda: grid_sample(grad_img, grid, **kw)),
        ("sample3 as 3 x 1 ch", lambda: [grid_sample(grad_img[:, c:c + 1], grid, **kw) for c in range(3)]),
        ("reduce", reduce),
        ("  reduce: mul 6-D", r_mul6),
        ("  reduce: sum 6-D", r_sum6),
        ("  reduce: movedim*scale", r_movedim_scale),
        ("  reduce: permute copy", r_permute_copy),
        ("  alt: flat 4-D", r_flat4),
        ("  alt: flat 4-D + contig", r_flat4_contig),
        ("forward+backward", full),
    ]
    print(f"device={device} shape={tuple(args.shape)} "
          f"ANTSTORCH_MPS_GRID_SAMPLE={os.environ.get('ANTSTORCH_MPS_GRID_SAMPLE', 'auto')} "
          f"torch={torch.__version__}")
    for name, fn in rows:
        print(f"  {name:22s} {1000 * _time(fn, device, args.repeats):9.2f} ms")


if __name__ == "__main__":
    main()
