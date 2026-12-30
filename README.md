# Tensor-KAN

Tensor-KAN provides a PyTorch implementation of the Tensor
Kolmogorov--Arnold Neural Network (**TenKAN**) for elliptic interface problems.

## Highlights

- Coordinate-wise one-dimensional KAN encoders and a low-rank product-sum decoder.
- Interface-aware trial function $u(\boldsymbol{x}) = U(\boldsymbol{x}) + \mathbf{1}_{\{\phi(\boldsymbol{x})\leq 0\}} V(\boldsymbol{x})$.
- Bulk, boundary, solution-jump and flux-jump residuals.
- AdamW, L-BFGS and geodesic Levenberg--Marquardt (GDLM) optimizers.
- Optional separable spatial derivatives for TenKAN.
- Double precision and configurable random seeds.

## Examples and layout

Folder names are case-sensitive and do not follow the paper's numbering.

| Folder | Problem | Paper example |
|---|---|---|
| [Ex1](Ex1) | 2D Gaussian-mixture interface with spatially varying coefficients | Example 4.2 |
| [Ex2](Ex2) | 3D tanglecube interface with piecewise constant coefficients | Example 4.4, `ex_topologically` |

The standalone superellipse example has been removed. Ex2 adapts the local
`ex16_3D(3.35)` implementation; see [Ex2/README.md](Ex2/README.md) for its
equations, source-term convention and sampling.

```text
Tensor-KAN/
├── Ex1/
│   ├── data_gen.py
│   ├── evaluate.py
│   ├── loss_func.py
│   └── train.py
├── Ex2/
│   ├── README.md
│   ├── data_gen.py
│   └── train.py
├── module/
│   ├── kan.py                 # KANLinear, KAN, TenKAN
│   ├── model.py               # MLP and TNN models
│   ├── tenkan_derivatives.py  # separable TenKAN derivatives
│   ├── interface_loss.py
│   ├── interface_training.py
│   ├── optimizer.py           # AdamW, L-BFGS, GDLM
│   └── geodesiclm_v1.py       # numerical core required by GDLM
├── tests/
├── requirements.txt
└── LICENSE
```

The Python class, command-line model choice and documentation all use
`TenKAN`. Import the network with `from module.kan import TenKAN`.
Renaming the class does not change the parameter or spline-buffer names in
its state dictionary.

## Environment

Python 3.10 or newer is recommended. Install a PyTorch build appropriate for
your CPU or CUDA platform, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The original example was validated with Python 3.11.4, PyTorch 2.0.1+cu118,
NumPy 1.24.3, SciPy 1.10.1, Matplotlib 3.7.1, Numba 0.57.0,
scikit-optimize 0.9.0 and pyDOE 0.3.8.

## Quick start

Run from the repository root. This small configuration checks installation;
it is not intended to reproduce the paper's accuracy:

```bash
python Ex1/train.py \
  --model-type TenKAN --optimizer-type adam --iterations 1 \
  --k 3 --grid-size 15 --spline-order 6 --rank 5 \
  --kan-hidden 2 --kan-depth 1 \
  --n-inner 32 --n-boundary 16 --n-interface 8 \
  --interface-candidates 10000 --test-points 100 --eval-batch-size 64 \
  --tenkan-derivatives separable --no-plots
```

The `adam` option selects AdamW. One epoch performs 50 full-batch updates.
Use `--iterations` to set the epoch/iteration budget.

## Representative paper configurations

Ex1, Gaussian mixture at frequency K=3:

```bash
python Ex1/train.py \
  --model-type TenKAN --optimizer-type gdlm --iterations 1600 \
  --k 3 --grid-size 15 --spline-order 6 --rank 5 \
  --kan-hidden 5 --kan-depth 2 --tenkan-derivatives separable \
  --dtype float64 --seed 1234 \
  --n-inner 2100 --n-boundary 160 --n-interface 160
```

Ex2, tanglecube at frequency k=3 and beta-minus/beta-plus=1000/1:

```bash
python Ex2/train.py \
  --model-type TenKAN --optimizer-type gdlm --iterations 2000 \
  --k 3 --beta-inside 1000 --beta-outside 1 \
  --n-inner 6000 --n-boundary 720 --n-interface 1200 \
  --rank 5 --grid-size 15 --spline-order 6 --kan-hidden 4 --kan-depth 2 \
  --tenkan-derivatives separable --seed 1234
```

Each command performs one run. Repeat and aggregate separately for the
paper's five-run averages. Small CPU runs and manufactured-residual tests
validate the public training paths; paper-scale accuracy has not been
re-benchmarked as part of these repository changes.

## Main options

| Option | Meaning | Default |
|---|---|---|
| --model-type | TenKAN, KAN, MLP or TNN | TenKAN |
| --optimizer-type | adam, lbfgs or gdlm | gdlm |
| --iterations | AdamW epochs or optimizer iterations | optimizer/example dependent |
| --k | Exact-solution frequency; geometry stays fixed | 5 in Ex1; 3 in Ex2 |
| --grid-size | KAN spline-grid resolution M | 15 |
| --spline-order | B-spline degree/order setting | 6 |
| --rank | Separation rank | 5 for TenKAN |
| --tenkan-derivatives | autograd or separable | autograd |
| --seed | Random seed | 1234 |
| --dtype | Precision | float64 |
| --output-root | Parent output directory | results under the example folder |

Use `python Ex1/train.py --help` or `python Ex2/train.py --help`
for example-specific options. Ex2 provides `--device cpu` and `--device cuda`;
Ex1 selects CUDA automatically when available.

## Outputs and verification

Runs save `model.pt`, `metrics.json` and `metrics.csv`.
Ex1 additionally saves `error_metrics.txt`; Ex2 saves `config.json` and
`fields.npz`, and its model state includes all spline buffers.
Plots are generated unless `--no-plots` is specified.
Results and model weights are excluded from version control.

```bash
python -m unittest discover -s tests -v
```

## Citation

Please cite the associated accepted manuscript when using this implementation:

> A Tensor Kolmogorov--Arnold Neural Network for Solving Elliptic Interface
> Problems (publication details to be added).

## License

Released under the [MIT License](LICENSE).
