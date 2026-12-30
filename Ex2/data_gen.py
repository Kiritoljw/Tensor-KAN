"""Paper Example 4.3: superellipse, reconstructed from its published formulas.

No matching standalone source survived in the supplied local source tree.
The residual convention follows Ex1: -div(beta grad u) = f and plus-minus jumps.
"""
import math
import torch

DIM = 2
L = 1.0
PAPER_LABEL = "ex:superellipse4.3"


def level_set(points):
    return points[:, 0:1]**4 / 0.7**2 + points[:, 1:2]**4 / 0.1**2 - 1


def exact_parts(points, K=3):
    x, y = points[:, :1], points[:, 1:2]
    return torch.exp(x)*torch.cos(y), torch.exp(x.square())*torch.cos(y)


def sample_interface(n, *, device, dtype):
    # A ray intersects x^4/a^4 + y^4/b^4 = 1 at exactly one positive radius.
    theta = torch.arange(n, device=device, dtype=dtype) * (2*math.pi/n)
    c, s = theta.cos(), theta.sin()
    radius = (c**4/0.7**2 + s**4/0.1**2).pow(-0.25)
    points = torch.stack((radius*c, radius*s), dim=1)
    normal = torch.cat((4*points[:, :1]**3/0.7**2,
                        4*points[:, 1:2]**3/0.1**2), dim=1)
    return points, normal / normal.norm(dim=1, keepdim=True)


def databuild(x_in, x_bc, x_interface, normal, sign, device=None, K=3,
              beta_inside=1., beta_outside=1.):
    x, y = x_in[:, :1], x_in[:, 1:2]
    minus, plus = exact_parts(x_in)
    beta = torch.where(sign > .5, beta_inside, beta_outside)
    # Delta(exp(x)cos(y))=0; Delta(exp(x^2)cos(y))=(1+4x^2)u+.
    f = torch.where(sign > .5, torch.zeros_like(minus),
                    -beta_outside*(1+4*x.square())*plus)
    bm, bp = exact_parts(x_bc)
    boundary = torch.where(level_set(x_bc) <= 0, bm, bp)
    im, ip = exact_parts(x_interface)
    xi, yi = x_interface[:, :1], x_interface[:, 1:2]
    gm = torch.cat((im, -torch.exp(xi)*torch.sin(yi)), dim=1)
    gp = torch.cat((2*xi*ip, -torch.exp(xi.square())*torch.sin(yi)), dim=1)
    flux = ((beta_outside*gp-beta_inside*gm)*normal).sum(dim=1, keepdim=True)
    return (
        {"inner": x_in, "boundary": x_bc, "interface": x_interface},
        {"inner": {"f": f.detach(), "sign": sign, "beta": beta,
                   "grad_beta": torch.zeros_like(x_in)},
         "boundary": {"g_D": boundary.detach()},
         "interface": {"w": (ip-im).detach(), "v": flux.detach(),
                       "normal_vector": normal,
                       "ibeta1": torch.full_like(im, beta_inside),
                       "ibeta2": torch.full_like(im, beta_outside)}})
