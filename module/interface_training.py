"""Shared public training entry for the constant-coefficient interface examples."""
import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .gradient import caches_clear
from .interface_loss import prepare_train_state
from .kan import KAN, KANProductSum
from .model import Shallow_Deep_ext, TNNProductSum
from .optimizer import adam_train, lbfgs_train, lm_train, gdlm_train
from .sampler import random_bbox_sampler


def build_parser(dim):
    p = argparse.ArgumentParser(description="Constant-coefficient elliptic interface benchmark")
    p.add_argument("--model-type", choices=["TenKAN", "KAN", "MLP", "TNN"], default="TenKAN")
    p.add_argument("--optimizer-type", choices=["adam", "lbfgs", "lm", "gdlm"], default="gdlm")
    p.add_argument("--iterations", "--lm-iter", dest="iterations", type=int)
    p.add_argument("--beta-inside", type=float, default=1.)
    p.add_argument("--beta-outside", type=float, default=1.)
    p.add_argument("--k", type=int, default=3, help="frequency for Ex3; inactive for Ex2")
    p.add_argument("--n-inner", type=int, default=1600 if dim == 2 else 6000)
    p.add_argument("--n-boundary", type=int, default=320 if dim == 2 else 720)
    p.add_argument("--n-interface", type=int, default=400 if dim == 2 else 1200)
    p.add_argument("--rank", type=int, help="default: 5 for TenKAN, 20 for TNN")
    p.add_argument("--grid-size", type=int, default=15)
    p.add_argument("--spline-order", type=int, default=6)
    p.add_argument("--kan-hidden", type=int, default=5 if dim == 2 else 4)
    p.add_argument("--kan-depth", type=int, default=2)
    p.add_argument("--tenkan-derivatives", choices=["autograd", "separable"], default="autograd")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dtype", choices=["float64"], default="float64")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--adam-lr", type=float, default=.005)
    p.add_argument("--test-points", type=int, default=90000)
    p.add_argument("--eval-batch-size", type=int, default=8192)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--run-id")
    p.add_argument("--no-plots", action="store_true")
    return p


def boundary_points(n, dim, length, device):
    faces = []
    for face in range(2*dim):
        count = n // (2*dim) + int(face < n % (2*dim))
        x = (2*torch.rand(count, dim, device=device)-1)*length
        x[:, face//2] = -length if face % 2 == 0 else length
        faces.append(x)
    return torch.cat(faces)


def build_model(args, dim):
    if args.model_type == "TenKAN":
        return KANProductSum(d=dim, p=args.rank, hidden=args.kan_hidden,
                             depth=args.kan_depth, out_features=2,
                             grid_size=args.grid_size, spline_order=args.spline_order)
    if args.model_type == "KAN":
        width = 8 if dim == 2 else 10
        return KAN([dim, width, width, 2], grid_size=args.grid_size,
                   spline_order=args.spline_order, base_activation=torch.nn.Tanh)
    if args.model_type == "MLP":
        return Shallow_Deep_ext(dim, 30, 2, layers=4)
    # Preserve the 3D source's coordinate-MLP settings; rank is model specific.
    return TNNProductSum(d=dim, p=args.rank, hidden=20, depth=2, out_features=2)


def loss_generator(model, data, backend):
    """Use exactly the same pointwise residual functions for all optimizers."""
    states = prepare_train_state(model, dict(model.named_parameters()), data,
                                 tenkan_derivatives=backend)

    def component(net, function, axes, values):
        params = dict(net.named_parameters())
        residual = torch.func.vmap(function, axes)(params, *values)
        return residual.square().mean()

    while True:
        yield {name: (component, (function, axes, values[1:]))
               for name, (function, axes, values) in states.items()}


def evaluate(model, problem, args, device):
    # Preserve the original examples' evaluation distributions.
    if problem.DIM == 2:
        n = int(np.sqrt(args.test_points))
        axis = torch.linspace(-problem.L, problem.L, n, device=device)
        grid = torch.meshgrid(axis, axis, indexing="ij")
        points = torch.stack([x.flatten() for x in grid], dim=1)
    else:
        points = (2*torch.rand(args.test_points, problem.DIM, device=device)-1)*problem.L
    predictions, references = [], []
    value_sq = gradient_sq = reference_sq = reference_gradient_sq = 0.
    for batch in points.split(args.eval_batch_size):
        x = batch.detach().requires_grad_(True)
        inside = problem.level_set(x).detach() <= 0
        out = model(x)
        pred = out[:, :1] + inside.to(x.dtype)*out[:, 1:2]
        minus, plus = problem.exact_parts(x, args.k)
        exact = torch.where(inside, minus, plus)
        grad_pred = torch.autograd.grad(pred.sum(), x)[0]
        grad_exact = torch.autograd.grad(exact.sum(), x)[0]
        valid = problem.level_set(x).detach().abs().reshape(-1) > 1e-8
        value_sq += float((pred.detach()[valid]-exact.detach()[valid]).square().sum())
        gradient_sq += float((grad_pred[valid]-grad_exact[valid]).square().sum())
        reference_sq += float(exact.detach()[valid].square().sum())
        reference_gradient_sq += float(grad_exact[valid].square().sum())
        predictions.append(pred.detach())
        references.append(exact.detach())
    pred, exact = torch.cat(predictions), torch.cat(references)
    error = (pred-exact).abs()
    eps = torch.finfo(pred.dtype).tiny
    metrics = {
        "l2_error": float(error.square().mean().sqrt()),
        "relative_l2_error": float(error.square().sum().sqrt()/exact.square().sum().sqrt().clamp_min(eps)),
        "linf_error": float(error.max()),
        "relative_linf_error": float(error.max()/exact.abs().max().clamp_min(eps)),
        "relative_gradient_error": (gradient_sq/max(reference_gradient_sq, eps))**.5,
        "relative_broken_h1_error": ((value_sq+gradient_sq)/max(reference_sq+reference_gradient_sq, eps))**.5,
        "test_points_actual": len(points),
    }
    return metrics, points.detach(), pred, exact


def plot_results(points, prediction, exact, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xyz = points.cpu().numpy()
    fields = [exact, prediction, (prediction-exact).abs()]
    fig = plt.figure(figsize=(15, 4))
    for i, (field, title) in enumerate(zip(fields, ["Exact", "Prediction", "Absolute error"])):
        if xyz.shape[1] == 2:
            ax = fig.add_subplot(1, 3, i+1)
            artist = ax.scatter(xyz[:, 0], xyz[:, 1], c=field.cpu().numpy().ravel(), s=3, cmap="viridis")
            ax.set_aspect("equal")
        else:
            ax = fig.add_subplot(1, 3, i+1, projection="3d")
            stride = max(1, len(xyz)//15000)
            artist = ax.scatter(*xyz[::stride].T, c=field.cpu().numpy().ravel()[::stride], s=2, cmap="viridis")
            ax.set_zlabel("z")
        ax.set(xlabel="x", ylabel="y", title=title)
        fig.colorbar(artist, ax=ax, shrink=.7)
    fig.tight_layout()
    fig.savefig(directory/"fields.png", dpi=180)
    plt.close(fig)


def main(problem, example_dir):
    args = build_parser(problem.DIM).parse_args()
    if args.rank is None:
        args.rank = 20 if args.model_type == "TNN" else 5
    if args.iterations is None:
        args.iterations = {"adam": 410, "lbfgs": 20000, "lm": 1600, "gdlm": 1600}[args.optimizer_type]
        if problem.DIM == 3 and args.optimizer_type in ("lm", "gdlm"):
            args.iterations = 2000
    for name in ("iterations", "n_inner", "n_boundary", "n_interface", "rank",
                 "grid_size", "kan_hidden", "kan_depth", "test_points", "eval_batch_size",
                 "beta_inside", "beta_outside"):
        if getattr(args, name) <= 0:
            raise ValueError(name+" must be positive")
    if args.tenkan_derivatives == "separable" and args.model_type != "TenKAN":
        raise ValueError("separable derivatives require --model-type TenKAN")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float64)
    torch.backends.cudnn.deterministic = True
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    root = args.output_root or example_dir/"results"
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_"+args.model_type+"_"+args.optimizer_type
    if Path(run_id).name != run_id or run_id in (".", "..", ""):
        raise ValueError("run-id must be a single directory name")
    output = root/run_id
    output.mkdir(parents=True, exist_ok=False)
    (output/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    model = build_model(args, problem.DIM).to(device)
    if problem.DIM == 2:
        bbox = np.array([[-problem.L]*problem.DIM, [problem.L]*problem.DIM])
        inner = torch.as_tensor(random_bbox_sampler(args.n_inner, problem.DIM, bbox, random="Hammersley"),
                                device=device, dtype=torch.float64)
    else:
        inner = (2*torch.rand(args.n_inner, problem.DIM, device=device)-1)*problem.L
    boundary = boundary_points(args.n_boundary, problem.DIM, problem.L, device)
    interface, normal = problem.sample_interface(args.n_interface, device=device, dtype=torch.float64)
    data = problem.databuild(inner, boundary, interface, normal,
                             (problem.level_set(inner) <= 0).to(inner.dtype),
                             device=device, K=args.k,
                             beta_inside=args.beta_inside, beta_outside=args.beta_outside)
    # Targets are fixed data, never part of the parameter-differentiation graph.
    data = tuple({key: ({k: v.detach() for k, v in value.items()}
                         if isinstance(value, dict) else value.detach())
                  for key, value in dictionary.items()} for dictionary in data)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if args.optimizer_type in ("lm", "gdlm"):
        states = prepare_train_state(model, dict(model.named_parameters()), data,
                                     tenkan_derivatives=args.tenkan_derivatives)
        if args.optimizer_type == "lm":
            params, stats = lm_train(states, LM_iter=args.iterations, return_stats=True)
        else:
            params, _, stats = gdlm_train(states, LM_iter=args.iterations, return_stats=True)
        # Merge optimized parameters into a complete state including spline grids.
        model.load_state_dict({**model.state_dict(), **params})
    else:
        generator = loss_generator(model, data, args.tenkan_derivatives)
        if args.optimizer_type == "adam":
            _, stats = adam_train(generator, model, epoch=args.iterations,
                                   learning_rate=args.adam_lr, return_stats=True)
        else:
            _, stats = lbfgs_train(generator, model, max_iter=args.iterations, return_stats=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None
    caches_clear()
    metrics, points, pred, exact = evaluate(model, problem, args, device)
    metrics.update(example=example_dir.name, paper_label=problem.PAPER_LABEL,
                   model_type=args.model_type, optimizer_type=args.optimizer_type,
                   seed=args.seed, dtype="float64", device=str(device),
                   beta_inside=args.beta_inside, beta_outside=args.beta_outside,
                   n_inner=len(inner), n_boundary=len(boundary), n_interface=len(interface),
                   interface_max_abs_phi=float(problem.level_set(interface).abs().max()),
                   trainable_parameters=sum(p.numel() for p in model.parameters()),
                   iterations_requested=args.iterations, iterations_actual=stats["actual_iterations"],
                   training_time_seconds=seconds, peak_gpu_memory_mib=peak)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, output/"model.pt")
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    with (output/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)
    np.savez_compressed(output/"fields.npz", points=points.cpu().numpy(),
                        prediction=pred.cpu().numpy(), exact=exact.cpu().numpy())
    if not args.no_plots:
        plot_results(points, pred, exact, output)
    print(json.dumps(metrics, indent=2))
    print("Results:", output)
