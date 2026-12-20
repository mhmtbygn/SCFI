"""Fast checks of the network identities used by SCFI (run: python -m pytest -q tests)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_helpers import graph  # noqa: E402
from structural import vals, matrix  # noqa: E402


def random_graph(seed, n=14, p=0.35):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n))
    for k in range(n - 1):
        a[k, k + 1] = a[k + 1, k] = rng.lognormal()
    extra = np.triu(rng.random((n, n)) < p, 2)
    w = rng.lognormal(size=(n, n))
    a[extra] = w[extra]
    a = np.triu(a, 1)
    return a + a.T


def incidence(n, i, j):
    B = np.zeros((n, len(i)))
    B[i, np.arange(len(i))] = 1
    B[j, np.arange(len(i))] = -1
    return B


def test_foster_sum_and_closure_bounds():
    for seed in range(20):
        a = random_graph(seed)
        n = len(a)
        i, j, t = graph(a)
        g = a[i, j]
        gw, ell, gain, kap, R, tc, P = vals(n, i, j, t, g)
        assert abs(ell.sum() - (n - 1)) < 1e-9
        assert np.all((kap >= 0) & (kap <= 1 + 1e-12))
        assert 0 <= gw <= 1


def test_triangle_closure_ratio_on_a_triangle():
    # Lone triangle with unit conductances: leverage 2/3, rho_e = 1/3, and the triangle detour
    # (resistance 2) is the whole alternative path, so rho_tri = 1/(1 + 2) = rho_e and kappa = 1.
    a = matrix(3, np.array([0, 0, 1]), np.array([1, 2, 2]), np.ones(3))
    i, j, t = graph(a)
    gw, ell, gain, kap, R, tc, P = vals(3, i, j, t, a[i, j])
    assert np.allclose(1 - ell, 1 / 3)
    assert np.allclose(kap, 1.0)
    # Unequal weights: g = (2, 1, 1) on edges (0,1), (0,2), (1,2); for edge (0,1),
    # r_tri = 2 and rho_tri = 1/(1 + 2 * 2) = 0.2 (Eq. 24).
    a = matrix(3, np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([2.0, 1.0, 1.0]))
    i, j, t = graph(a)
    g = a[i, j]
    gw, ell, gain, kap, R, tc, P = vals(3, i, j, t, g)
    e = int(np.flatnonzero((i == 0) & (j == 1))[0])
    assert np.isclose(kap[e] * (1 - ell[e]), 1 / (1 + g[e] * 2.0))


def test_hodge_projector_and_single_edge_update():
    rng = np.random.default_rng(7)
    a = random_graph(3)
    n = len(a)
    i, j, t = graph(a)
    g = a[i, j]
    B = incidence(n, i, j)
    L = (B * g) @ B.T
    Lp = np.linalg.pinv(L)
    Pi = np.eye(len(g)) - g[:, None] * (B.T @ Lp @ B)
    assert np.allclose(Pi @ Pi, Pi, atol=1e-10)
    assert np.allclose(B @ Pi, 0, atol=1e-10)
    s = rng.normal(size=n)
    s -= s.mean()
    f = rng.normal(size=len(g))

    def flow(gg):
        LL = (B * gg) @ B.T
        p = np.linalg.pinv(LL) @ (s - B @ (gg * f))
        return gg * (B.T @ p + f)

    q = flow(g)
    e, r = 4, 0.7
    g2 = g.copy()
    g2[e] *= 1 + r
    ell = g[e] * B[:, e] @ Lp @ B[:, e]
    predicted = r * q[e] / (1 + r * ell) * Pi[:, e]
    assert np.allclose(flow(g2) - q, predicted, atol=1e-9)


def test_signed_rank_p_exact():
    from scipy.stats import wilcoxon
    from graph_helpers import signed_rank_p

    d = np.array([0.3, -1.2, 2.5, 4.1, -0.7, 1.9, 3.3, 0.9, -2.2, 5.0])
    assert abs(signed_rank_p(d) - wilcoxon(d, method="exact").pvalue) < 1e-12
    assert signed_rank_p(np.arange(1, 101) * 0.01) == 2 / 2**100


def test_passive_darcy_field_is_helicity_free():
    from helicity import H, beltrami, signed_cos

    x, y, z = np.meshgrid(*[np.arange(40) * H] * 3, indexing="ij")
    k = np.exp(np.sin(x) + 0.5 * y)
    p = np.cos(y) + x * z
    gp = np.stack(np.gradient(p, H), -1)
    u = -k[..., None] * gp
    c = signed_cos(u)
    assert np.nanmedian(np.abs(c)) < 0.01
    rng = np.random.default_rng(0)
    assert np.nanmedian(np.abs(signed_cos(rng.normal(size=u.shape)))) > 0.3
    # a Beltrami field has positive helicity, and its mirror-handed version negative helicity
    assert np.nanmean(signed_cos(beltrami(rng, u.shape, 1.0))) > 0.5
    assert np.nanmean(signed_cos(beltrami(rng, u.shape, -1.0))) < -0.5


def test_dissipation_bound_on_participation_rank():
    rng = np.random.default_rng(3)
    n = 12
    A = np.triu((rng.random((n, n)) < 0.5) * rng.uniform(0.5, 2.0, (n, n)), 1)
    A[np.arange(n - 1), np.arange(1, n)] = 1.0  # a path keeps the graph connected
    A = A + A.T
    i, j = np.nonzero(np.triu(A, 1))
    g = A[i, j]
    B = np.zeros((n, len(g)))
    B[i, np.arange(len(g))], B[j, np.arange(len(g))] = 1.0, -1.0
    Lp = np.linalg.pinv(B @ np.diag(g) @ B.T)
    S = np.arange(len(g))
    for _ in range(20):
        s = rng.normal(size=n)
        s -= s.mean()
        q = g * (B.T @ (Lp @ s))
        H = (np.diag(1 / g) - B.T @ Lp @ B) * np.outer(q, q)
        ev = np.clip(np.linalg.eigvalsh(H), 0, None)
        d = np.diag(H)
        assert np.allclose(d, (1 - g * np.diag(B.T @ Lp @ B)) * q**2 / g)
        assert ev.sum() ** 2 / (ev @ ev) <= d.sum() ** 2 / (d @ d) + 1e-9


def test_dipole_locality_and_subadditivity():
    rng = np.random.default_rng(5)
    n = 14
    A = np.triu((rng.random((n, n)) < 0.45) * rng.uniform(0.3, 3.0, (n, n)), 1)
    A[np.arange(n - 1), np.arange(1, n)] = 1.0
    A = A + A.T
    i, j = np.nonzero(np.triu(A, 1))
    g = A[i, j]
    m = len(g)
    B = np.zeros((n, m))
    B[i, np.arange(m)], B[j, np.arange(m)] = 1.0, -1.0
    Lp = np.linalg.pinv(B @ np.diag(g) @ B.T)
    ell = g * np.diag(B.T @ Lp @ B)
    S = np.flatnonzero(ell < 1 - 1e-9)[: max(4, m // 2)]
    K_SS = (np.diag(1 / g) - B.T @ Lp @ B)[np.ix_(S, S)]

    def prank(H):
        ev = np.clip(np.linalg.eigvalsh(H), 0, None)
        return ev.sum() ** 2 / (ev @ ev)

    grams = []
    for e0 in S:
        s = B[:, e0]
        q = g * (B.T @ (Lp @ s))
        assert np.isclose(q[e0], ell[e0])
        assert np.isclose(np.sum(q**2 / g), ell[e0] / g[e0])
        H = K_SS * np.outer(q[S], q[S])
        d0 = H[list(S).index(e0), list(S).index(e0)]
        lstar = ell[S[S != e0]].min()
        r = prank(H)
        assert r <= (np.trace(H) / d0) ** 2 + 1e-9
        assert (np.trace(H) / d0) ** 2 <= (1 + (1 - lstar) / ell[e0]) ** 2 + 1e-9
        assert (1 + (1 - lstar) / ell[e0]) ** 2 <= (1 + 1 / ell[e0]) ** 2 + 1e-12
        grams.append((H, r))
    for _ in range(20):
        k = rng.choice(len(grams), size=rng.integers(2, 6), replace=False)
        assert prank(sum(grams[t][0] for t in k)) <= sum(grams[t][1] for t in k) + 1e-9
