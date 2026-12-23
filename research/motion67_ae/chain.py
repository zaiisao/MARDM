"""Family of intrinsic decoders for HumanML3D. Use candidate.py as the entry point.
The historical sweep settings in Config are experimental controls.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import torch
import motion67 as m
from fixed_lengths import PARENT, LENGTHS, PAD, norm, dot, unit, radial, offset, sqrt_pos

UP = (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
FEET = (7, 8, 10, 11)


@dataclass(frozen=True)
class Config:
    # Upper parent mixing, knee proposal and root velocity sharing.
    upper: float = 0.0
    ka: float = 0.67
    kh: float = 0.0
    carry: float = 1.0
    pad: float = 1.0
    hip: float = 1.0
    scheme: str = "ratio"
    lens: str = "ray"
    smooth: float = 0.0
    filter: str = "old"
    root: float = 1.0
    bfilter: float = 0.0
    footing: float = 1.0
    amp: float = 0.0
    smoothing: str = "xy"
    curb: float = 0.0
    spread: int = 0
    reserve: float = 0.002
    tilt: float = 0.0
    upper_damp: float = 0.0
    passes: int = 0
    stiffness: float = 0.45
    sweep: float = 0.0
    aim: float = 0.0
    minbend: float = 0.0


def pied(v):
    r = np.sqrt(np.sum(v[..., [0, 2]] ** 2, axis=-1, keepdims=True) + 1.0e-16)
    u = v.copy()
    u[..., [0, 2]] *= -v[..., 1:2] / r
    u[..., 1:2] = r
    coef = np.asarray(PAD)
    return coef[:, :1] * v + coef[:, 1:] * u


def delta(r):
    return np.diff(r, axis=0, prepend=np.zeros_like(r[:1]))


def rootencode(r, c):
    if c.filter == "old":
        return m._B(m._pinned(r), c.root)
    if c.filter == "dir":
        return m._pinned(r)
    if c.filter == "leak":
        return 0.985 * delta(r) + 0.015 * r
    raise ValueError


def rootdecode(x, c):
    if c.filter == "old":
        return m._pinned(m._B(x, c.root, True), True)
    if c.filter == "dir":
        return m._pinned(x, True)
    if c.filter == "leak":
        from scipy.signal import lfilter

        return lfilter([1.0], [1.0, -0.985], x, axis=0)
    raise ValueError


def encode(x, c=Config()):
    x = m._valid(x)
    yaw = np.r_[0.0, 2 * np.cumsum(x[:, 0])]
    dr = m._rotate(x[:, 1:3], yaw[1:])
    r = np.vstack([np.zeros((1, 2)), dr.cumsum(axis=0)])
    y = rootencode(r[1:], c)
    rel = m._rotate(x[:, 4:].reshape(-1, 21, 3), yaw[:-1, None])
    q = np.zeros((len(x), 22, 3))
    q[:, 1:] = rel
    q[:, 0, 1] = x[:, 3]
    v = q[:, 10:12] - q[:, 7:9]
    point = q[:, 7:9] + c.pad * pied(v) + (1.0 - c.pad) * m.ALPHA * v
    point[:, :, m.XZ] += (r[:-1] - r[:-1].mean(0))[:, None]
    # The two foot slots carry a world point and a filtered direction vector.
    u = m._B(m._flux(point), m.L, True)
    h = m._B(v, 0.25) * c.footing
    b = q.copy()
    for j in UP:
        b[:, j] -= c.upper * q[:, PARENT[j]]
    b[:, 1:3] -= c.hip * q[:, :1]
    b[:, 4:6] -= c.ka * q[:, 7:9] + c.kh * q[:, 1:3]
    z = m._reverse(b)
    if c.bfilter > 0:
        z[:, 1:3] = m._B(b[:, 1:3], c.bfilter)
        z[:, 4:6] = m._B(b[:, 4:6], c.bfilter)
    z[:-1, 1:, m.XZ] += c.carry * dr[:-1, None]
    z[:-1, 1:3, m.XZ] += c.amp * dr[:-1, None]
    z[:, 7:9], z[:, 10:12] = u - h, u + h
    return np.column_stack((x[:, 0], y, z[:, 0, 1], z[:, 1:].reshape(len(x), 63)))


@lru_cache(maxsize=300)
def mats(n, root, filt, bfilter):
    eye = np.eye(n)
    config = Config(root=root, filter=filt)
    if filt in ("old", "dir"):
        x = m._B(eye, root, True) if filt == "old" else eye
        # _pinned uses a column broadcast for any number of columns.
        R = m._pinned(x, True)
    else:
        R = rootdecode(eye, config)
    return tuple(
        torch.from_numpy(a.copy())
        for a in (
            R,
            m._undo(eye),
            m._B(eye, 0.25, True),
            m._B(eye, bfilter, True) if bfilter > 0 else eye,
        )
    )


class _Point(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u):
        a = m._inverse_centre(u.detach().cpu().numpy())
        ctx.a = a
        return torch.as_tensor(a, dtype=u.dtype, device=u.device)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        a = m.centre_vjp(ctx.a, g.detach().cpu().numpy())
        return torch.as_tensor(a, dtype=g.dtype, device=g.device)


def linear(x, tag, c, adj=False):
    if tag == "root":
        if not adj:
            return rootdecode(x, c)
        if c.filter == "old":
            return m._B(m._pinned(x, True), c.root, True)
        if c.filter == "dir":
            return m._pinned(x, True)
        if c.filter == "leak":
            return rootdecode(x[::-1], c)[::-1].copy()
        raise ValueError(c.filter)
    if tag == "body":
        if not adj:
            return m._undo(x)
        g = -x.copy()
        for i in range(1, len(g)):
            g[i] += 0.9 * g[i - 1]
        g[-1] *= 10
        return g
    if tag == "foot":
        return m._B(x, 0.25, True)
    if tag == "hip":
        return m._B(x, c.bfilter, True)
    raise ValueError(tag)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tag, c):
        ctx.tag, ctx.c = tag, c
        return torch.as_tensor(
            linear(x.detach().cpu().numpy(), tag, c), device=x.device, dtype=x.dtype
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        return (
            torch.as_tensor(
                linear(g.detach().cpu().numpy(), ctx.tag, ctx.c, True),
                device=g.device,
                dtype=g.dtype,
            ),
            None,
            None,
        )


def xyz(v):
    return torch.stack((v[..., 0], torch.zeros_like(v[..., 0]), v[..., 1]), -1)


def unpack(y, c):
    n = len(y)
    if n > 384:

        def R(x):
            return _Linear.apply(x, "root", c)

        def U(x):
            return _Linear.apply(x, "body", c)

        def B(x):
            return _Linear.apply(x, "foot", c)

        def E(x):
            return _Linear.apply(x, "hip", c)
    else:
        R, U, B, E = (a.to(y).matmul for a in mats(n, c.root, c.filter, c.bfilter))
    rt = R(y[:, 1:3])
    steps = rt - torch.cat((torch.zeros_like(rt[:1]), rt[:-1]))
    rr = torch.cat((torch.zeros_like(rt[:1]), rt[:-1]))
    z = y[:, 4:].reshape(n, 21, 3)
    point = _Point.apply((z[:, 6:8] + z[:, 9:11]) * 0.5) + xyz(rr.mean(0))
    v = B((z[:, 9:11] - z[:, 6:8]).reshape(n, 6)).reshape(n, 2, 3) * (0.5 / c.footing)
    vel = xyz(torch.cat((steps[:-1], torch.zeros_like(steps[:1]))))
    z = z - c.carry * vel[:, None]
    if c.amp:
        z = z.clone()
        z[:, :2] -= c.amp * vel[:, None]
    q = U(z.reshape(n, 63)).reshape(n, 21, 3)
    if c.bfilter > 0:
        q = q.clone()
        q[:, :2] = E(z[:, :2].reshape(n, 6)).reshape(n, 2, 3)
        q[:, 3:5] = E(z[:, 3:5].reshape(n, 6)).reshape(n, 2, 3)
    root = xyz(rr) + U(y[:, 3:4]) * y.new_tensor([0.0, 1.0, 0.0])
    return root, point, v, [None, *q.unbind(1)], steps[-1]


def anchor(v, c):
    return c.pad * offset(v) + (1.0 - c.pad) * m.ALPHA * v


def unrendered(parts, c):
    root, point, v, u, last = parts
    d = xyz(root[:, [0, 2]])
    a = point - anchor(v, c)
    w = [None] * 22
    w[0] = root
    for j in (1, 2):
        w[6 + j] = a[:, j - 1]
        w[9 + j] = a[:, j - 1] + v[:, j - 1]
        w[j] = u[j] + (1 - c.hip) * d + c.hip * root
        w[j + 3] = u[j + 3] + (1 - c.ka - c.kh) * d + c.ka * w[6 + j] + c.kh * w[j]
    for j in UP:
        w[j] = u[j] + (1 - c.upper) * d + c.upper * w[PARENT[j]]
    return torch.stack(w, dim=1)


def export(y, w, last):
    yaw = torch.cat((y.new_zeros(1), 2 * torch.cumsum(y[:, 0], 0)))

    def rotate(q, angle):
        x, z = q[..., 0], q[..., -1]
        a, b = angle.cos(), angle.sin()
        return torch.stack([a * x + b * z, -b * x + a * z], -1)

    d = torch.cat((w[:, 0, [0, 2]].diff(dim=0), last[None]))
    q = w[:, 1:] - xyz(w[:, 0, [0, 2]])[:, None]
    xz = rotate(q, yaw[:-1, None])
    joints = torch.stack((xz[:, :, 0], q[:, :, 1], xz[:, :, 1]), -1)
    return torch.cat((y[:, :1], rotate(d, yaw[1:]), w[:, 0, 1:2], joints.flatten(1)), 1)


def sat(x, limit, band):
    # C1 compression from the last band metres to the open radius.
    gap = torch.minimum(torch.full_like(x, band), 0.5 * limit)
    t = (x - limit + gap).clamp_min(0.0)
    return torch.where(t > 0, limit - gap.square() / (gap + t).clamp_min(1.0e-15), x)


def endpoints(point, v, L, c):
    foot = unit(v) * L[10:12, None]
    ankles = point - anchor(foot, c)
    l, r = ankles.unbind(1)
    radii = L[1:3] + L[4:6] + L[7:9]
    span = norm(r - l)
    ell = sat(span, radii.sum(), 0.01) if c.reserve else torch.minimum(span, radii.sum())
    centre = l + (r - l) * 0.5
    half = unit(r - l) * ell * 0.5
    return torch.stack((centre - half, centre + half), 1), foot, radii


def _lens(root, a, R, c):
    center = a[:, 0] + (a[:, 1] - a[:, 0]) * (R[0] / R.sum())
    direction = unit(root - center)
    q = center[:, None] - a
    h = dot(q, direction[:, None])
    reach = (-h + sqrt_pos(h * h + (R[:, None].square() - dot(q, q)))).amin(1).clamp_min(0.0)
    scale = norm(root - center)
    radius = sat(scale, reach, c.reserve) if c.reserve else torch.minimum(scale, reach)
    return torch.where(scale <= reach - c.reserve, root, center + direction * radius)


def soften(w, n):
    # High-frequency part of a trajectory. Removing it conserves
    # constant velocity on every interior frame of a linear segment.
    q = w.reshape(-1, n, *w.shape[1:])
    z = q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]
    h = torch.zeros_like(q)
    h[:, :-2] += z
    h[:, 1:-1] -= 2 * z
    h[:, 2:] += z
    return h.reshape_as(w) / 16.0


def pelvis(root, a, R, c, n):
    if c.lens == "close":
        from fixed_lengths import _reach

        bind = lambda q: _reach(q, a, R, False)[0]
    else:
        bind = lambda q: _lens(q, a, R, c)
    r = bind(root)
    for _ in range(c.spread):
        diff = r - root
        sm = diff - soften(diff, n)
        if c.sweep:
            v = diff.reshape(-1, n, 3)
            avg = (
                torch.cat([v[:, :1], v[:, :-1]], 1) + 2 * v + torch.cat([v[:, 1:], v[:, -1:]], 1)
            ).reshape_as(diff) * 0.25
            sm = sm + (avg - sm) * c.sweep
        r = bind(root + 0.9 * sm)
    return r


def legs(root, a, u, L, c, n):
    # Two triangles sharing the hip-to-ankle diagonal. The sign of each
    # bend is represented by a direction within the corresponding plane.
    p = root[:, None]
    v = a - p
    d = norm(v)
    z = unit(v)
    h, t, s = L[1:3, None], L[4:6, None], L[7:9, None]
    hip = torch.stack(u[1:3], 1) - (1.0 - c.hip) * p * root.new_tensor([0.0, 1.0, 0.0])
    k = (
        torch.stack(u[4:6], 1)
        + c.kh * hip
        + c.ka * v
        + (c.ka + c.kh - 1) * p * root.new_tensor([0.0, 1.0, 0.0])
    )
    if c.smooth:
        # Zero response on a consistent skeleton. Gate each clip separately.
        residuals = torch.cat([norm(hip) - h, norm(k - hip) - t, norm(v - k) - s], dim=1)
        energy = residuals.reshape(-1, n, 6).square().mean((1, 2), keepdim=True)
        weight = (c.smooth * energy / (energy + 0.003**2)).repeat_interleave(n, dim=0)
        if "x" in c.smoothing:
            hip = hip - weight * soften(hip + p, n)
        if "y" in c.smoothing:
            k = k - weight * soften(k + p, n)
    bend = k - (s * hip + t * v) / (t + s)
    hn = unit(hip)
    # squared diagonal is (d-h)^2 + x^2 = (t+s)^2 - y^2
    lo = (d - h).square()
    hi = (t + s).square()
    budget = (hi - lo).clamp_min(0.0)
    xmin = ((t - s).square() - lo).clamp_min(0.0)
    xmax = torch.minimum(4 * d * h, budget)
    X = 2 * d * h * (1 - dot(hn, z)).clamp_min(0.0)
    Y = dot(bend, bend) * (t + s).square() / (t * s)
    if c.scheme == "ratio":
        val = budget * X / (X + Y).clamp_min(1.0e-15)
    elif c.scheme == "blend":
        lam = c.tilt
        if c.minbend:
            # A nearly straight leg is ill conditioned for recovering knee depth
            # from the hip angle. Fade out this contribution at full extension.
            soft = (dot(bend, bend) / (c.minbend * c.minbend)).clamp(0, 1)
            lam = lam * soft * (2 - soft)
        val = (1 - lam) * (budget * X / (X + Y).clamp_min(1.0e-15)) + lam * X
    elif c.scheme == "hip":
        val = X
    elif c.scheme == "knee":
        val = budget - Y
    else:
        raise ValueError(c.scheme)
    x = torch.minimum(torch.maximum(val, xmin), xmax)
    cosine = (1 - x / (2 * d * h).clamp_min(1.0e-13)).clamp(-1, 1)
    H = h * (cosine * z + sqrt_pos(1 - cosine.square()) * radial(hn, z))
    H = torch.where(d < 1e-10, hn * h, H)
    axis = unit(v - H)
    diag = norm(v - H)
    length = ((t.square() - s.square() + diag.square()) / (2 * diag).clamp_min(1.0e-12)).clamp(
        -t, t
    )
    K = H + length * axis + sqrt_pos(t * t - length * length) * radial(bend, axis)
    # Straight legs have one unique internal configuration. At the reach
    # boundary, cancellation in 1 - cos^2(theta) can create a spurious
    # knee circle of radius O(sqrt(eps)) and spoil finite differences.
    straight = d >= h + t + s - 1.0e-12
    H = torch.where(straight, h * z, H)
    K = torch.where(straight, (h + t) * z, K)
    return p + H, p + K


def preferred(root, u, L, c, n):
    if c.curb:
        # Deliberately foot-independent measure of root uncertainty.
        rel = torch.stack(u[1:3], 1) - (1.0 - c.hip) * root[:, None] * root.new_tensor(
            [0.0, 1.0, 0.0]
        )
        e = (norm(rel) - L[1:3, None]).reshape(-1, n, 2).square().mean((1, 2))
        wt = c.curb * (e / (e + 0.003**2)).repeat_interleave(n)[:, None]
        root = root - wt * soften(root, n)
    return root


def render(parts, c, blocks=None):
    root, point, v, u, last = parts
    L = root.new_tensor([0.0, *LENGTHS])
    a, foot, R = endpoints(point, v, L, c)
    n = blocks if blocks else len(root)
    root = preferred(root, u, L, c, n)
    P = pelvis(root, a, R, c, n)
    H, K = legs(P, a, u, L, c, n)
    if c.passes:
        # Re-estimate the two bend proportions and plane directions from
        # an intermediate trajectory. The endpoints never change here.
        assert c.upper == c.hip == c.ka == c.kh == 0
        h0, k0 = H, K
        raw = torch.stack([u[j] for j in (1, 2, 4, 5)], dim=1) + xyz(P[:, [0, 2]])[:, None]
        e = (torch.cat([H, K], 1) - raw).reshape(-1, n, 12).square().mean((1, 2))
        gain = (c.stiffness * e / (e + 0.003**2)).repeat_interleave(n)[:, None, None]
        from dataclasses import replace

        cfg = replace(c, smooth=0.0)
        for _ in range(c.passes):
            h = H - gain * soften(H, n) + c.aim * (h0 - H)
            k = K - gain * soften(K, n) + c.aim * (k0 - K)
            guesses = torch.cat([h, k], 1) - xyz(P[:, [0, 2]])[:, None]
            inputs = [None, guesses[:, 0], guesses[:, 1], None, guesses[:, 2], guesses[:, 3]]
            H, K = legs(P, a, inputs, L, cfg, n)
    w = [None] * 22
    w[0] = P
    for j, x in ((1, H), (4, K), (7, a), (10, a + foot)):
        w[j : j + 2] = x.unbind(1)
    if c.upper_damp:
        assert c.upper == 0.0
        q = torch.stack([u[j] for j in UP], 1) + xyz(P[:, [0, 2]])[:, None]
        guess = {0: P, **dict(zip(UP, q.unbind(1)))}
        diffs = torch.stack([guess[j] - guess[PARENT[j]] for j in UP], 1)
        e = (norm(diffs) - L[list(UP), None]).reshape(-1, n, len(UP)).square().mean((1, 2))
        gain = (c.upper_damp * e / (e + 0.003**2)).repeat_interleave(n)[:, None, None]
        smooth_guess = q - gain * soften(q, n) - xyz(P[:, [0, 2]])[:, None]
        u = list(u)
        for j, x in zip(UP, smooth_guess.unbind(1)):
            u[j] = x
    for j in UP:
        k = PARENT[j]
        target = u[j] - (1 - c.upper) * (w[k] - xyz(P[:, [0, 2]]))
        w[j] = w[k] + L[j] * unit(target)
    return torch.stack(w, dim=1)


def decode(y, c=Config(), *, fixed=True, world=True):
    numpy = isinstance(y, np.ndarray)
    y = torch.tensor(y) if numpy else y
    dtype = y.dtype
    y = y.double()
    parts = unpack(y, c)
    w = render(parts, c) if fixed else unrendered(parts, c)
    out = w if world else export(y, w, parts[-1])
    return out.detach().numpy() if numpy else out.to(dtype)


# Version one, retained only for the recorded comparison. Use candidate.py for the final code.
CHOSEN = Config(
    ka=0.0, hip=0.0, carry=1.2, amp=-0.45, footing=1.25, smooth=0.9, curb=0.6, reserve=0.0
)
