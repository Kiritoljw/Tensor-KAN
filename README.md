# Tensor-KAN

Official implementation of the paper "A Tensor Kolmogorov--Arnold Neural Network for Solving Elliptic Interface Problems".(publication details to be added)

Tensor-KAN provides a PyTorch implementation of the Tensor
Kolmogorov-Arnold Neural Network (**TenKAN**) for elliptic interface problems. The code is organized on modularity, enabling users to easily customize, extend, and integrate its various components into their projects. 

## Highlights

- Coordinate-wise one-dimensional KAN encoders and a low-rank product-sum decoder.
- Interface-aware trial function $u(\boldsymbol{x}) = U(\boldsymbol{x}) + \mathbf{1}_{\{\phi(\boldsymbol{x})\leq 0\}} V(\boldsymbol{x})$.
- Bulk, boundary, solution-jump and flux-jump residuals.
- AdamW, L-BFGS and geodesic Levenberg--Marquardt (GDLM) optimizers.
- Optional separable spatial derivatives for TenKAN.
- Double precision and configurable random seeds.

## Examples and layout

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
│   ├── kan.py                 
│   ├── model.py               
│   ├── tenkan_derivatives.py  
│   ├── interface_loss.py
│   ├── interface_training.py
│   ├── optimizer.py           # AdamW, L-BFGS, LM
│   └── geodesiclm_v1.py       
├── tests/
├── requirements.txt
└── LICENSE
```

The Python class, command-line model choice and documentation all use
`TenKAN`. Import the network with `from module.kan import TenKAN`.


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


## Citation

Please cite the associated accepted manuscript when using this implementation:

> A Tensor Kolmogorov--Arnold Neural Network for Solving Elliptic Interface
> Problems (publication details to be added).

## License

Released under the [MIT License](LICENSE).
