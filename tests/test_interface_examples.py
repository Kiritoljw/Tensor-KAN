"""Verify geometry, manufactured PDE data, jumps and saved-model restoration."""
import importlib.util
from pathlib import Path
import unittest

import torch

from module.interface_loss import prepare_train_state
from module.interface_training import build_model, build_parser

ROOT = Path(__file__).resolve().parents[1]


def load_problem(name):
    spec = importlib.util.spec_from_file_location(name+"_data", ROOT/name/"data_gen.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExactModel(torch.nn.Module):
    def __init__(self, problem, k):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.))
        self.problem, self.k = problem, k

    def forward(self, x):
        single = x.ndim == 1
        minus, plus = self.problem.exact_parts(x.reshape(-1, self.problem.DIM), self.k)
        out = self.scale*torch.cat((plus, minus-plus), dim=1)
        return out[0] if single else out


class ManufacturedTests(unittest.TestCase):
    def setUp(self):
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(1234)

    def test_superellipse_geometry_and_normals(self):
        p = load_problem("Ex2")
        points, normals = p.sample_interface(400, device="cpu", dtype=torch.float64)
        self.assertLess(float(p.level_set(points).abs().max()), 1e-12)
        self.assertTrue(torch.allclose(normals.norm(dim=1), torch.ones(400)))

    def test_tanglecube_sampler(self):
        p = load_problem("Ex3")
        points, normals = p.sample_interface(24, device="cpu", dtype=torch.float64)
        self.assertEqual(tuple(points.shape), (24, 3))
        self.assertTrue(torch.isfinite(points).all())
        self.assertTrue(torch.allclose(normals.norm(dim=1), torch.ones(24)))
        # The inherited sampler uses two Newton projection steps, not an exact root solve.
        self.assertLess(float(p.level_set(points).abs().max()), .1)

    def test_exact_fields_satisfy_all_residuals(self):
        for name in ("Ex2", "Ex3"):
            for beta_minus, beta_plus in ((1., 1.), (1., 10.), (1000., 1.)):
                with self.subTest(example=name, beta=(beta_minus, beta_plus)):
                    p = load_problem(name)
                    x = (2*torch.rand(12, p.DIM)-1)*p.L
                    interface, normal = p.sample_interface(12, device="cpu", dtype=torch.float64)
                    sign = (p.level_set(x) <= 0).to(x.dtype)
                    data = p.databuild(x, x, interface, normal, sign, device="cpu",
                                       K=3, beta_inside=beta_minus, beta_outside=beta_plus)
                    # Boundary residual uses U (outer branch) and these benchmarks' outer box is outside.
                    _, plus = p.exact_parts(x, 3)
                    data[1]["boundary"]["g_D"] = plus
                    model = ExactModel(p, 3)
                    states = prepare_train_state(model, dict(model.named_parameters()), data)
                    for family, (fn, axes, values) in states.items():
                        residual = torch.func.vmap(fn, axes)(*values)
                        self.assertLess(float(residual.abs().max()), 2e-10, family)

    def test_tkann_complete_state_roundtrip(self):
        args = build_parser(3).parse_args(["--rank", "5"])
        model = build_model(args, 3)
        state = model.state_dict()
        self.assertTrue(any(key.endswith(".grid") for key in state))
        clone = build_model(args, 3)
        clone.load_state_dict(state)
        x = torch.rand(5, 3)
        self.assertTrue(torch.equal(model(x), clone(x)))


if __name__ == "__main__":
    unittest.main()
