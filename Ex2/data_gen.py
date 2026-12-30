"""Paper tanglecube benchmark adapted from ex16_3D(3.35)/data_gen.py.

The projected oversampling/FPS sampler and manufactured PDE data are preserved.
See README.md for the sign convention of the source term.
"""
import math
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIM = 3
L = 2*math.pi/3
PAPER_LABEL = "ex_topologically"


def level_set(points):
    return 8*points.pow(4).sum(dim=1, keepdim=True) - 10*points.square().sum(dim=1, keepdim=True) + 5


def exact_parts(points, K=3):
    x, y, z = points[:, :1], points[:, 1:2], points[:, 2:3]
    return (torch.cos(K*x)*torch.sin(K*y)*torch.cos(K*z),
            torch.sin(K*x)*torch.sin(K*y)*torch.sin(K*z))


def sample_interface(n, *, device, dtype):
    # Original sampler uses this module's device and float64 internally.
    globals()["device"] = device
    points, normal = sample_tanglecube_interface(N_interface=n, L=L)
    return points.detach().to(dtype=dtype), normal.detach().to(dtype=dtype)

def sample_tanglecube_interface(
    N_interface: int = 200,
    L: float = 2*math.pi/3,
    oversample: int = 100,
    project_iters: int = 2,
    use_fps: bool = True,
    fps_cap: int = 2000000,
):
    """
    改进版 tanglecube 界面采样：
    1) 体内过采样，筛选 |φ| 最小的候选集合；
    2) 牛顿法法向投影，将候选点投影到 φ=0 上（迭代 project_iters 次）；
    3) 可选：最远点采样(FPS)提升界面上的均匀性（候选数限制为 fps_cap 以内）。

    返回：界面点 coords 与单位外法向 normals。
    """

    def _phi(xyz):
        x = xyz[:, 0]; y = xyz[:, 1]; z = xyz[:, 2]
        return 8*(x**4 + y**4 + z**4) - 10*(x**2 + y**2 + z**2) + 5

    def _grad_phi(xyz):
        x = xyz[:, 0]; y = xyz[:, 1]; z = xyz[:, 2]
        gx = 32*(x**3) - 20*x
        gy = 32*(y**3) - 20*y
        gz = 32*(z**3) - 20*z
        return torch.stack([gx, gy, gz], dim=1)

    def _project_to_surface(xyz, iters: int):
        pts = xyz
        for _ in range(max(0, iters)):
            phi = _phi(pts).unsqueeze(1)
            g = _grad_phi(pts)
            g2 = (g*g).sum(dim=1, keepdim=True) + 1e-14
            pts = pts - phi * g / g2
        return pts

    def _farthest_point_sampling(xyz, m):
        """贪心FPS，返回选中索引。复杂度 O(Nm)。"""
        N = xyz.shape[0]
        m = int(min(max(1, m), N))
        idxs = torch.empty(m, dtype=torch.long, device=xyz.device)
        # 随机起点（也可选离均值最远点）
        start = torch.randint(low=0, high=N, size=(1,), device=xyz.device)
        idxs[0] = start
        # 维护每个点到已选集合的最小距离
        d2 = torch.full((N,), float('inf'), dtype=xyz.dtype, device=xyz.device)
        last = xyz[start, :].view(1, 3)
        diff = xyz - last
        d2 = torch.minimum(d2, (diff*diff).sum(dim=1))
        for i in range(1, m):
            nxt = torch.argmax(d2)
            idxs[i] = nxt
            last = xyz[nxt, :].view(1, 3)
            diff = xyz - last
            d2 = torch.minimum(d2, (diff*diff).sum(dim=1))
        return idxs

    # 1) 体内过采样并筛选 |φ| 最小的 K 个候选
    M = max(N_interface*oversample, N_interface)
    xyz = (2*torch.rand(M, 3, dtype=torch.float64, device=device) - 1.0) * L
    phi = _phi(xyz)
    K = min(M, max(4*N_interface, N_interface))  # 候选规模：默认 ~4x
    _, idx = torch.topk(-torch.abs(phi), k=K)  # 取 |φ| 最小的 K 个
    cand = xyz[idx, :]

    # 2) 法向投影至 φ=0
    cand_proj = _project_to_surface(cand, project_iters)

    # 3) FPS 提升均匀性（限制候选上限以避免 O(Nm) 过大）
    if use_fps and cand_proj.shape[0] > N_interface:
        if cand_proj.shape[0] > fps_cap:
            # 先随机下采样到 fps_cap 再做 FPS
            sel = torch.randperm(cand_proj.shape[0], device=cand_proj.device)[:fps_cap]
            cand_small = cand_proj[sel]
            idx_fps = _farthest_point_sampling(cand_small, N_interface)
            pts = cand_small[idx_fps]
        else:
            idx_fps = _farthest_point_sampling(cand_proj, N_interface)
            pts = cand_proj[idx_fps]
    else:
        # 候选数量刚好或不启用FPS，则取前 N_interface 个
        pts = cand_proj[:N_interface]

    # 计算法向
    g = _grad_phi(pts)
    g_norm = torch.norm(g, dim=1, keepdim=True) + 1e-14
    n = g / g_norm

    coords = pts.to(device).requires_grad_(True)
    normals = n.to(device)
    return coords, normals
def databuild(x_in, x_bc, x_interface, normal, sign, device=device, K:int=3,
              beta_inside: float = 1.0, beta_outside: float = 20.0):
    """3D *tanglecube* 界面分段常系数 Poisson 方程（式(3.35)）

    示例：界面 Γ 满足 8x^4 + 8y^4 + 8z^4 - 10x^2 - 10y^2 - 10z^2 = -5。
    水平集 φ = 8x^4 + 8y^4 + 8z^4 - 10x^2 - 10y^2 - 10z^2 + 5；φ<=0 为 inside。

    PDE: ∇·(β∇u)=q, 训练用 -∇·(β∇u)=f ⇒ f=-q。

    解：inside u^- = cos(kx) sin(ky) cos(kz); outside u^+ = sin(kx) sin(ky) sin(kz)。
    Laplacian: Δu^± = -3 k^2 u^± ⇒ q^± = -3 k^2 β^± u^± ⇒ f = 3 k^2 β u。
    跳跃：w = u^+ - u^-; v = β^+ ∂_n u^+ - β^- ∂_n u^-。
    """
    x_dict = {}
    data_dict = {}

    # 基本量
    x = x_in[:, 0:1]; y = x_in[:, 1:2]; z = x_in[:, 2:3]
    inside_mask_bool = (sign > 0.5)
    inside_mask = inside_mask_bool.to(torch.float64)

    beta_minus = torch.tensor(float(beta_inside), dtype=torch.float64, device=x_in.device)
    beta_plus  = torch.tensor(float(beta_outside), dtype=torch.float64, device=x_in.device)
    beta = beta_minus*inside_mask + beta_plus*(1.0 - inside_mask)
    grad_beta = torch.zeros(x_in.shape[0], 3, dtype=torch.float64, device=x_in.device)

    k = torch.tensor(float(K), dtype=torch.float64, device=x_in.device)
    u_in = torch.cos(k*x) * torch.sin(k*y) * torch.cos(k*z)
    u_out = torch.sin(k*x) * torch.sin(k*y) * torch.sin(k*z)
    lap_in = -3.0*(k**2) * u_in
    lap_out = -3.0*(k**2) * u_out
    lap_u = torch.where(inside_mask_bool, lap_in, lap_out)
    f = -beta * lap_u  # f = -β Δu = 3 k^2 β u

    xb = x_bc[:,0:1]; yb = x_bc[:,1:2]; zb = x_bc[:,2:3]
    g_in = torch.cos(k*xb) * torch.sin(k*yb) * torch.cos(k*zb)
    g_out = torch.sin(k*xb) * torch.sin(k*yb) * torch.sin(k*zb)
    g_D = g_out  # 默认外部解

    xi = x_interface[:,0:1]; yi = x_interface[:,1:2]; zi = x_interface[:,2:3]
    u_minus = torch.cos(k*xi) * torch.sin(k*yi) * torch.cos(k*zi)
    u_plus  = torch.sin(k*xi) * torch.sin(k*yi) * torch.sin(k*zi)
    w = u_plus - u_minus

    ux_in = -k*torch.sin(k*xi) * torch.sin(k*yi) * torch.cos(k*zi)
    uy_in =  k*torch.cos(k*xi) * torch.cos(k*yi) * torch.cos(k*zi)
    uz_in = -k*torch.cos(k*xi) * torch.sin(k*yi) * torch.sin(k*zi)
    ux_out =  k*torch.cos(k*xi) * torch.sin(k*yi) * torch.sin(k*zi)
    uy_out =  k*torch.sin(k*xi) * torch.cos(k*yi) * torch.sin(k*zi)
    uz_out =  k*torch.sin(k*xi) * torch.sin(k*yi) * torch.cos(k*zi)
    grad_minus_n = ux_in*normal[:,0:1] + uy_in*normal[:,1:2] + uz_in*normal[:,2:3]
    grad_plus_n  = ux_out*normal[:,0:1] + uy_out*normal[:,1:2] + uz_out*normal[:,2:3]
    beta_i_minus = torch.full_like(grad_minus_n, float(beta_inside))
    beta_i_plus  = torch.full_like(grad_plus_n, float(beta_outside))
    v = beta_i_plus*grad_plus_n - beta_i_minus*grad_minus_n

    x_dict["inner"] = x_in
    x_dict["boundary"] = x_bc
    x_dict["interface"] = x_interface
    data_dict["inner"] = {"f": f.to(device), "sign": sign, "beta": beta.to(device), "grad_beta": grad_beta.to(device)}
    data_dict["boundary"] = {"g_D": g_D.to(device)}
    data_dict["interface"] = {"w": w.to(device), "v": v.to(device), "normal_vector": normal,
                               "ibeta1": beta_i_minus.to(device), "ibeta2": beta_i_plus.to(device)}
    return x_dict, data_dict
