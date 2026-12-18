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
    tiny = torch.finfo(g.dtype).tiny
    ds = shape / shape.norm().clamp_min(tiny) * (rho * math.sqrt(1 - eta))
    dc = color / color.norm().clamp_min(tiny) * (rho * math.sqrt(eta))
    return torch.cat((ds + dc, ds - dc), dim=1) / ROOT2


class Orthogonal(base.Intervention):
    @torch.no_grad()
    def perturb(self, g, lam):
        if self.current != lam:
            self.finish()
            self.current = lam
            self.steps = 0
            self.stats = torch.zeros(4, device=g.device, dtype=torch.float64)
        self.steps += 1
        eta = ETA[self.mode]
        red, green = g.chunk(2, dim=1)
        self.stats[0] += (red + green).square().sum() / 2
        self.stats[1] += (red - green).square().sum() / 2
        delta = project(g, self.rho, eta)
        dr, dg = delta.chunk(2, dim=1)
        actual = delta.norm()
        self.stats[2] += actual
        errors = torch.stack([(actual - self.rho).abs(),
            ((dr + dg).norm() / ROOT2 - self.rho * math.sqrt(1 - eta)).abs(),
            ((dr - dg).norm() / ROOT2 - self.rho * math.sqrt(eta)).abs()])
        self.stats[3] = torch.maximum(self.stats[3], errors.max())
        return delta

    def finish(self):
        if self.current is not None:
            super().finish()
            self.trace[-1]["eta"] = ETA[self.mode]


if __name__ == "__main__":
    example = torch.tensor([[1., 3., -2., 0.], [0., 2., 1., -1.]],device="cuda")
    for mode, eta in ETA.items():
        probe = Orthogonal(mode, 42, .03, .5, 1e-12)
        delta = probe.perturb(example, 0)
        probe.finish()
        assert (delta * example).sum() > 0
        print("Verified", mode, probe.max_error, flush=True)
    with patch.object(base, "Intervention", Orthogonal), patch.object(
            base, "methods", ["lassonet", "adv_lassonet", *ETA]):
        base.main(Path(sys.argv[1]))
