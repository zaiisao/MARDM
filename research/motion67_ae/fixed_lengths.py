"""Fixed-length world decoder for unpadded [T,22,3] or [B,T,22,3] tensors in metres.

Use project(w, **decoder.SELECTED) after the Motion67 inverse. No inferred contacts or post-sample
foot locking. Reference skeleton from 40 archived HumanML3D clips. The
construction is piecewise differentiable. See README for reach and singularities.
"""

import torch

# Joint zero is the pelvis. Index j-1 is the length from PARENT[j] to j.
PARENT = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
LENGTHS = (
    0.1030739696,
    0.1098833686,
    0.1315682388,
    0.3936232033,
    0.3901882173,
    0.1431902198,
    0.4324330098,
    0.4256434147,
    0.0573647364,
    0.1433818065,
    0.1494190707,
    0.2193600525,
    0.1374868014,
    0.1433828322,
    0.1030392258,
    0.131613988,
    0.1229843811,
    0.2568399026,
    0.2630918622,
    0.2660118392,
    0.2698763334,
)
PAD = ((0.8742025229334831, -0.17766558007718497), (0.8587828885316848, -0.19065765396408593))
TIP = ((1.4024810168743134, 0.056020757134048464), (1.4080958211421966, 0.0038720518942745212))


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def unit(x, alt=None):
    n = norm(x)
    if alt is None:
        alt = x.new_tensor([1.0, 0.0, 0.0])
    return torch.where(n > 1e-11, x / n.clamp_min(1e-11), alt)


def radial(x, u):
    # Pick a deterministic perpendicular if the submitted direction is collinear.
    aux = torch.eye(3, dtype=x.dtype, device=x.device)[u.abs().argmin(-1)]
    return unit(x - u * dot(x, u), unit(aux - u * dot(aux, u)))


def sqrt_pos(x):
    return torch.where(x > 1e-15, x.clamp_min(1e-15).sqrt(), torch.zeros_like(x))


def offset(v, coeff=PAD):
    c = v.new_tensor(coeff)
    r = (v[..., 0:1].square() + v[..., 2:3].square() + 1e-16).sqrt()
    s = -v[..., 1:2] / r
    up = torch.cat((v[..., 0:1] * s, r, v[..., 2:3] * s), -1)
    return c[:, :1] * v + c[:, 1:] * up


def support(w, coeff=PAD):
    return w[..., 7:9, :] + offset(w[..., 10:12, :] - w[..., 7:9, :], coeff)


def _feet(w, L, anchor):
    a = w[..., 7:9, :]
    v = w[..., 10:12, :] - a
    d = unit(v) * L[10:12, None]
    if anchor == "pad":
        a = a + offset(v) - offset(d)
    elif anchor == "centre":
        a = a + 0.875 * (v - d)
    elif anchor == "ankle":
        pass
    else:
        raise ValueError("Unknown foot anchor")
    return a, d


def _reach(root, a, r, vertical):
    # With three freely rotating bones, radius runs from zero to their sum.
    # If the two ankle balls are disjoint, minimally reduce their separation.
    l, b = a.unbind(-2)
    axis = unit(b - l)
    extra = (norm(b - l) - r.sum()).clamp_min(0) / 2
    l, b = l + extra * axis, b - extra * axis
    e = norm(b - l)
    # Project the root onto the intersection. Test the two spherical caps first.
    pl = l + unit(root - l) * r[0]
    pr = b + unit(root - b) * r[1]
    along = (r[0].square() - r[1].square() + e.square()) / (2 * e.clamp_min(1e-9))
    along = along.clamp(-r[0], r[0])
    circle = l + along * axis + sqrt_pos(r[0].square() - along.square()) * radial(root - l, axis)
    outside_l = norm(root - l) > r[0]
    outside_b = norm(root - b) > r[1]
    q = torch.where(
        outside_l & (norm(pl - b) <= r[1]),
        pl,
        torch.where(outside_b & (norm(pr - l) <= r[0]), pr, circle),
    )
    q = torch.where(outside_l | outside_b, q, root)
    endpoints = torch.stack([l, b], -2)
    if vertical:
        # Nearest y at the original x,z whenever both balls allow it.
        v = root.unsqueeze(-2) - endpoints
        room = r.square() - v[..., 0].square() - v[..., 2].square()
        reach = sqrt_pos(room)
        bottom = (endpoints[..., 1] - reach).amax(-1, keepdim=True)
        top = (endpoints[..., 1] + reach).amin(-1, keepdim=True)
        ok = (room >= 0).all(-1, keepdim=True) & (bottom <= top)
        pr = torch.cat((root[..., :1], root[..., 1:2].clamp(bottom, top), root[..., 2:]), -1)
        if vertical is True:
            # Hard preference, retained as a discontinuous negative control only.
            q = torch.where(ok, pr, q)
        else:
            # Fade to the nearest 3D solution near horizontal legs or vanishing
            # intersection. A convex blend of two feasible roots is feasible.
            margin = (top - bottom).clamp_min(0)
            t = (margin / vertical).clamp(0, 1)
            q = q + (pr - q) * (t * t * (3 - 2 * t))
    return q, endpoints


def _smooth(x):
    return (
        x
        + torch.cat((x[..., :1, :, :], x[..., :-1, :, :]), -3) * 0.5
        + torch.cat((x[..., 1:, :, :], x[..., -1:, :, :]), -3) * 0.5
    ) * 0.5


def _legs(root, h, k, a, L, n_iter, temporal=0, weight=1.0):
    # Fixed endpoints. Improve the hip and knee guesses jointly before the
    # analytic two-sphere solve. Smooth only the correction during the first temporal steps.
    u0 = L[1:3, None]
    u1 = L[4:6, None]
    u2 = L[7:9, None]
    h0, k0 = h, k
    for step in range(n_iter + temporal):
        x, y, z = h - root, k - h, a - k
        u, v, w = unit(x), unit(y), unit(z)
        r1, r2, r3 = norm(x) - u0, norm(y) - u1, norm(z) - u2
        uv, vw = dot(u, v), dot(v, w)
        # Eliminate rows 1 and 3 of J J^T. Limit steps near straight legs.
        beta = (r2 + uv * r1 + vw * r3) / (1 - uv.square() + weight * (1 - vw.square())).clamp_min(
            0.025
        )
        h = h - u * r1 + (v - uv * u) * beta
        k = k + w * r3 + (vw * w - v) * beta * weight
        if step < temporal:
            h = h0 + _smooth(h - h0)
            k = k0 + _smooth(k - k0)
    # Hip sphere with thigh/shin reach interval.
    axis = unit(a - root)
    D = norm(a - root)
    s = unit(h - root)
    co = dot(s, axis)

    def cos_bound(d):
        return ((D.square() + u0.square() - d.square()) / (2 * D.clamp_min(1e-10) * u0)).clamp(
            -1, 1
        )

    lo, hi = cos_bound(u1 + u2), cos_bound(abs(u1 - u2))
    c = torch.maximum(lo, torch.minimum(co, hi))
    h = root + u0 * torch.where(
        (co < lo) | (co > hi), c * axis + sqrt_pos(1 - c * c) * radial(s, axis), s
    )
    # Closest point to k on the circle of feasible knees.
    d = norm(a - h)
    axis = unit(a - h)
    along = (u1.square() - u2.square() + d.square()) / (2 * d.clamp_min(1e-10))
    along = along.clamp(-u1, u1)
    k = h + axis * along + sqrt_pos(u1.square() - along.square()) * radial(k - h, axis)
    return h, k


def project(
    world,
    *,
    anchor="pad",
    iterations=2,
    upper="nearest",
    canonical=False,
    temporal=0,
    weight=1.0,
    lengths=LENGTHS,
    vertical=False,
    tangent=0.0,
    spread=0,
):
    """Fixed tree lengths. No changes to the motion encoder. Internal float64
    improves numerical accuracy at full extension. The returned dtype matches
    world. By default retain world coordinates, including a possible root shift.
    Set canonical=True to set first root x,z to zero by one clip translation.
    """
    if world.ndim not in (3, 4) or world.shape[-2:] != (22, 3) or not world.is_floating_point():
        raise ValueError("Expected floating world poses with shape [...,T,22,3]")
    w = world.double()
    L = w.new_tensor([0.0, *lengths])
    nodes = list(w.unbind(-2))
    if anchor == "fk":
        for j in range(1, 22):
            i = PARENT[j]
            nodes[j] = nodes[i] + L[j] * unit(w[..., j, :] - w[..., i, :])
    else:
        a, d = _feet(w, L, anchor)
        r = L[1:3] + L[4:6] + L[7:9]
        root, a = _reach(nodes[0], a, r, vertical)
        for _ in range(spread):
            sm = _smooth((root - nodes[0]).unsqueeze(-2)).squeeze(-2)
            root, _ = _reach(nodes[0] + 0.9 * sm, a, r, vertical)
        h, k = _legs(
            root.unsqueeze(-2), w[..., 1:3, :], w[..., 4:6, :], a, L, iterations, temporal, weight
        )
        if tangent:
            # Curvature correction fades to zero with the squared correction.
            # This variant is an ablation, never needed for length feasibility.
            scale = norm(h - w[..., 1:3, :]) ** 2 + norm(k - w[..., 4:6, :]) ** 2
            alpha = tangent * scale / (scale + 0.003**2)

            def denoise(v):
                lo = _smooth(v)
                return v + alpha * (2 * lo - _smooth(lo) - v)

            h, k = _legs(root.unsqueeze(-2), denoise(h), denoise(k), a, L, iterations, 0, weight)
        nodes[0] = root
        for j, q in ((1, h), (4, k), (7, a), (10, a + d)):
            nodes[j : j + 2] = q.unbind(-2)
        for j in (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21):
            i = PARENT[j]
            base = nodes[i] if upper == "nearest" else w[..., i, :]
            nodes[j] = nodes[i] + L[j] * unit(w[..., j, :] - base)
    y = torch.stack(nodes, -2)
    if canonical:
        y = y - y[..., 0:1, 0:1, :] * y.new_tensor([1.0, 0.0, 1.0])
    return y.to(world.dtype)
