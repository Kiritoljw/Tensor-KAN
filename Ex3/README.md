# Ex3: three-dimensional tanglecube interface

Corresponds to paper Example 4.4, label `ex_topologically`.
The source implementation is the local `ex16_3D(3.35)` benchmark.
`data_gen.py` preserves its projected oversampling/farthest-point interface
sampler and manufactured-data builder. The public entry uses the shared
training runner and residuals, correcting the old LM keyword mismatch and
adding configurable evaluation sizes, precision metadata and complete model
serialization.

The domain is `[-2*pi/3,2*pi/3]^3` and the interface is
`8*(x^4+y^4+z^4)-10*(x^2+y^2+z^2)+5=0`.
Inside means `phi<=0`.
The exact solution is `cos(k*x)sin(k*y)cos(k*z)` inside and
`sin(k*x)sin(k*y)sin(k*z)` outside; the paper uses `k=3`.
The reaction coefficient is zero.

Source-sign convention: the implementation trains
`-div(beta grad u)=f`, so `f=+3*k^2*beta*u`.
The local manuscript prints the negative expression `-3*k^2*beta*u`,
which corresponds to `div(beta grad u)`. The original data generator
explicitly converts this to the positive RHS used by the negative-divergence
training residual; that consistent implementation is preserved here.

Run from the repository root:

```bash
python Ex3/train.py --model-type TenKAN --optimizer-type gdlm --iterations 2000 \
  --k 3 --beta-inside 1000 --beta-outside 1 \
  --n-inner 6000 --n-boundary 720 --n-interface 1200 \
  --rank 5 --grid-size 15 --spline-order 6 --kan-hidden 4 --kan-depth 2 \
  --seed 1234
```

Set the two beta options explicitly for other contrasts. Both default to 1;
the old source's CLI used `k=5` and beta values 1/1000, so do not rely on
those historical defaults to identify the paper's representative figure.

Volume and box-face points use uniform random sampling, as in the source.
Interface sampling retains 100x random oversampling, two normal Newton
projection steps and farthest-point selection. Projection is approximate;
`interface_max_abs_phi` is saved in metrics. Evaluation uses random volume
points. Use a smaller `--test-points` for installation checks.

Supports `adam` (AdamW), `lbfgs`, `lm`, `gdlm` and
`TenKAN`, `MLP`, `TNN`, `KAN`.
The original default structures are retained: TKANN uses rank 5 and
one-dimensional blocks `[1,4,4,5]`; TNN uses rank 20, width 20 and depth 2;
MLP uses four width-30 hidden layers; KAN uses `[3,10,10,2]`.
Add `--tenkan-derivatives separable` for the TKANN derivative path,
or `--device cpu --no-plots` for a CPU check.
The new runner saves a volume field/error view instead of generating the
historical 200,000-point interface plots automatically.

Outputs include full model state, config, JSON/CSV metrics, field samples and
an optional plot. No historical results or trained weights are included.
Each invocation performs one run, not a five-run average.
