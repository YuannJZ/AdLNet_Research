"""Batch L2 perturbations in orthogonal sum/difference channels, with clean refit."""
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import run_phase3a as base

ETA = {"shape_only": 0., "equal_energy": .5, "color_only": 1.}
ROOT2 = math.sqrt(2.)


def project(g, rho, eta):
    red, green = g.chunk(2, dim=1)
    shape = (red + green) / ROOT2
    color = (red - green) / ROOT2
    def component(x, limit):
        norm = torch.linalg.vector_norm(x, dtype=torch.float64)
        active = norm > 0
        unit = x / torch.where(active, norm, 1.).to(x.dtype)
        return unit * limit, active.float() * limit

    ds, rs = component(shape, rho * math.sqrt(1 - eta))
    dc, rc = component(color, rho * math.sqrt(eta))
    return torch.cat((ds + dc, ds - dc), dim=1) / ROOT2, rs, rc


class Orthogonal(base.Intervention):
    @torch.no_grad()
    def perturb(self, g, lam):
        if self.current != lam:
            self.finish()
            self.current = lam
            self.steps = 0
            self.shortfalls = torch.zeros((), device=g.device, dtype=torch.long)
            self.stats = torch.zeros(4, device=g.device, dtype=torch.float64)
        self.steps += 1
        eta = ETA[self.mode]
        red, green = g.chunk(2, dim=1)
        self.stats[0] += (red + green).square().sum() / 2
        self.stats[1] += (red - green).square().sum() / 2
        delta, rs, rc = project(g, self.rho, eta)
        target = torch.hypot(rs, rc)
        self.shortfalls += target < self.rho - 1e-7
        dr, dg = delta.chunk(2, dim=1)
        actual = delta.norm()
        self.stats[2] += actual
        errors = torch.stack([(actual - target).abs(),
            ((dr + dg).norm() / ROOT2 - rs).abs(),
            ((dr - dg).norm() / ROOT2 - rc).abs()])
        self.stats[3] = torch.maximum(self.stats[3], errors.max())
        return delta

    def finish(self):
        if self.current is not None:
            super().finish()
            self.trace[-1]["zero_projection_batches"] = int(self.shortfalls.item())
            self.trace[-1]["eta"] = ETA[self.mode]


if __name__ == "__main__":
    example = torch.tensor([[1., 3., -2., 0.], [0., 2., 1., -1.]],device="cuda")
    for mode, eta in ETA.items():
        probe = Orthogonal(mode, 42, .03, .5, 1e-12)
        delta = probe.perturb(example, 0)
        assert probe.perturb(torch.zeros_like(example), 0).norm() == 0
        probe.perturb(torch.ones_like(example), 0)
        probe.perturb(example * 1e-24, 0)
        probe.finish()
        assert (delta * example).sum() > 0
        print("Verified", mode, probe.max_error, flush=True)
    with patch.object(base, "Intervention", Orthogonal), patch.object(
            base, "methods", ["lassonet", "adv_lassonet", *ETA]):
        base.main(Path(sys.argv[1]))
