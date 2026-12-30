# Tensor-KAN

Tensor-KAN provides a PyTorch implementation of the Tensor
Kolmogorov--Arnold Neural Network (TKANN) for elliptic interface problems.

## Highlights

- Coordinate-wise one-dimensional KAN encoders with a low-rank product-sum
  decoder.
- Interface-aware trial function
  \(u(\boldsymbol{x})=U(\boldsymbol{x})+s(\boldsymbol{x})V(\boldsymbol{x})\).
- Bulk, boundary, solution-jump, and flux-jump residuals.
- AdamW, L-BFGS, Levenberg--Marquardt (LM), and geodesic-damped LM (GDLM)
  training options.
- An optimized separable derivative path for TKANN.
- Double-precision and deterministic-seed controls for reproducible numerical
  experiments.

## Repository layout

    Tensor-KAN/
    ├── module/
    │   ├── interface_loss.py
    │   ├── interface_training.py
    │   ├── gradient.py
    │   ├── geodesiclm_v1.py
    │   ├── kan.py
    │   ├── model.py
    │   ├── optimizer.py
    │   ├── sampler.py
    │   ├── tenkan_derivatives.py
    │   ├── utils.py
    │   └── visualize.py
    ├── Ex1/
    │   ├── train.py
    │   ├── data_gen.py
    │   ├── loss_func.py
    │   └── evaluate.py
    ├── Ex2/                 # paper Example 4.3: superellipse
    │   ├── README.md
    │   ├── data_gen.py
    │   └── train.py
    ├── Ex3/                 # paper Example 4.4: tanglecube
    │   ├── README.md
    │   ├── data_gen.py
    │   └── train.py
    ├── tests/
    ├── requirements.txt
    └── README.md

Folder names are case-sensitive. **Ex1** (formerly `ex2`) is the Gaussian-mixture
benchmark corresponding to paper Example 4.2. **Ex2** corresponds to Example 4.3
(`ex:superellipse4.3`), and **Ex3** to Example 4.4 (`ex_topologically`).
In the command-line interface, **TenKAN** denotes the TKANN model.

See [Ex2/README.md](Ex2/README.md) and [Ex3/README.md](Ex3/README.md)
for equations, provenance, coefficient settings, sampling and example commands.
Ex2 was reconstructed from the paper formulas because the historical standalone
source could not be located; Ex3 adapts the local `ex16_3D(3.35)` implementation.
The folder numbers are repository examples, not the paper's numbering.

## Environment

Python 3.10 or newer is recommended. Install a PyTorch build appropriate for
your CPU or CUDA platform first, and then install the remaining dependencies:

    python -m pip install -r requirements.txt

The code has been validated with Python 3.11.4, PyTorch 2.0.1+cu118,
NumPy 1.24.3, SciPy 1.10.1, Matplotlib 3.7.1, Numba 0.57.0,
scikit-optimize 0.9.0, and pyDOE 0.3.8.

## Quick start

Run commands from the repository root. The following small CPU-compatible
configuration is useful for checking the installation; it is not intended to
reproduce the reported accuracy:

    python Ex1/train.py \
      --model-type TenKAN \
      --optimizer-type adam \
      --iterations 1 \
      --k 3 \
      --grid-size 15 \
      --spline-order 6 \
      --rank 5 \
      --kan-hidden 2 \
      --kan-depth 1 \
      --n-inner 32 \
      --n-boundary 16 \
      --n-interface 8 \
      --interface-candidates 10000 \
      --test-points 100 \
      --eval-batch-size 64 \
      --tenkan-derivatives separable \
      --no-plots

## Reproduce Ex1 (paper Example 4.2)

The following command reproduces the representative \(K=3\) TKANN-GDLM
configuration:

    python Ex1/train.py \
      --model-type TenKAN \
      --optimizer-type gdlm \
      --iterations 1600 \
      --k 3 \
      --grid-size 15 \
      --spline-order 6 \
      --rank 5 \
      --kan-hidden 5 \
      --kan-depth 2 \
      --tenkan-derivatives separable \
      --dtype float64 \
      --seed 1234 \
      --n-inner 2100 \
      --n-boundary 160 \
      --n-interface 160

CUDA is used automatically when available. By default, each run is written to
a timestamped directory under **Ex1/results/**; generated result directories
are excluded from version control.

## Main options

| Option | Meaning | Default |
|---|---|---:|
| --model-type | Neural architecture (TenKAN selects TKANN) | TenKAN |
| --optimizer-type | adam, lbfgs, lm, or gdlm | gdlm |
| --iterations | Optimizer iteration budget | optimizer dependent |
| --k | Exact-solution oscillation frequency; Gaussian-mixture geometry is fixed | 5 |
| --grid-size | KAN spline-grid resolution \(M\) | 15 |
| --spline-order | Spline order | 6 |
| --rank | Separable rank \(p\) | 5 |
| --tenkan-derivatives | TKANN derivative implementation | autograd |
| --n-inner | Number of interior collocation points | 2100 |
| --n-boundary | Number of boundary points | 160 |
| --n-interface | Number of interface points | 160 |
| --seed | Random seed | 1234 |
| --dtype | Floating-point precision | float64 |
| --output-root | Parent directory for generated results | Ex1/results |

Use **python Ex1/train.py --help** for the complete option list.
Ex2 and Ex3 have their own `--help` options, including coefficient ratios and
explicit CPU/CUDA selection. All three examples accept
`--tenkan-derivatives separable` with the TenKAN model.

## Additional paper examples

    python Ex2/train.py --optimizer-type gdlm --iterations 1600 \
      --beta-inside 1 --beta-outside 10

    python Ex3/train.py --optimizer-type gdlm --iterations 2000 \
      --k 3 --beta-inside 1000 --beta-outside 1

These commands use the paper collocation counts (Ex2: 1600/320/400;
Ex3: 6000/720/1200 for volume/boundary/interface points). They execute one
training run, not a five-run average. This addition has been checked with
manufactured-residual tests and small CPU runs; the paper-scale accuracy has
not been re-benchmarked as part of the repository update.

## Verification

    python -m unittest discover -s tests -v

## Outputs

A standard run saves the trained state and numerical summaries, including
**model.pt**, **metrics.json**, **metrics.csv**, and (for Ex1) **error_metrics.txt**.
Ex2/Ex3 also save `config.json` and `fields.npz`; their model files include
all buffers required to restore the spline grids.
Diagnostic figures are generated unless **--no-plots** is specified.

Exact wall-clock times can vary with hardware, CUDA, and library versions.
Reported experiments use seed 1234 and double precision unless stated
otherwise.

## Citation

If this implementation contributes to your work, please cite the associated
manuscript:

> *A Tensor Kolmogorov--Arnold Neural Network for Solving Elliptic Interface
> Problems* (accepted manuscript; publication details to be added).

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for
details.
