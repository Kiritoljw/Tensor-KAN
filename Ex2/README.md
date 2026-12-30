# Ex2: two-dimensional superellipse interface

Corresponds to paper Example 4.3, label `ex:superellipse4.3`.
The computational domain is `[-1,1]^2`, and the interface is
`x^4/0.7^2 + y^4/0.1^2 = 1`.
The exact fields are `exp(x) cos(y)` inside and `exp(x^2) cos(y)` outside.
The source, solution jump and flux jump are manufactured from these fields.
The reaction coefficient is zero.

The standalone historical superellipse source could not be located in the
available local Python files or notebooks. This implementation reconstructs the
paper's geometry and formulas and reuses the public Ex1 residual/optimizer
implementations. It is not a recovered historical training artifact.

Run from the repository root:

```bash
python Ex2/train.py --model-type TenKAN --optimizer-type gdlm --iterations 1600 \
  --beta-inside 1 --beta-outside 1 --n-inner 1600 --n-boundary 320 \
  --n-interface 400 --rank 5 --grid-size 15 --spline-order 6 \
  --kan-hidden 5 --kan-depth 2 --seed 1234
```

Repeat with `--beta-inside 1 --beta-outside 10` and
`--beta-inside 10 --beta-outside 1` for the other paper settings.
The interior uses Hammersley points, each box edge uses random points, and
interface points lie exactly on the polar parameterization of the superellipse.
The polar-angle distribution is not uniform in arc length.
`--k` has no effect on this example.

Optional derivative acceleration:
`--tenkan-derivatives separable` (TenKAN only).
Other supported models: `MLP`, `TNN`, `KAN`; optimizers:
`adam` (AdamW, 50 updates/epoch), `lbfgs`, `lm`, `gdlm`.
Use `--device cpu`, `--no-plots`, `--test-points` and
`--output-root` to control resource usage and outputs.

Outputs include the full model state (including spline grids), configuration,
JSON/CSV error metrics, evaluated fields and a field/error figure.
Each invocation is a single run; paper-level five-repeat averages must be
formed from separate runs.
