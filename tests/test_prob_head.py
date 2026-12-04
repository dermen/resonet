# run with
# pytest -q tests/test_prob_head.py

import torch
from resonet.utils.prob_head import MoGHead, inv_reso_to_radius, radius_to_inv_reso


def _geom(n):
    # detdist (mm), pixsize (mm), wavelen (A), xdim, ydim (OLDWAY, 5 columns)
    g = torch.tensor([[200., 0.172, 0.98, 2463., 2527.], [300., 0.075, 1.2, 4096., 4096.]])
    return g[torch.arange(n) % 2]


def test_geometry_roundtrip():
    y = _geom(4).double()
    r = torch.tensor([50., 120., 300., 450.]).double()
    q = radius_to_inv_reso(r, y)
    r2, log_jac = inv_reso_to_radius(q, y)
    assert torch.allclose(r, r2)
    # log-Jacobian against finite differences
    eps = 1e-7
    r3, _ = inv_reso_to_radius(q + eps, y)
    assert torch.allclose(log_jac, torch.log((r3 - r2) / eps), atol=1e-4)


def _head(geom_dim0):
    torch.manual_seed(0)
    head = MoGHead(2, num_comp=3, geom_dim0=geom_dim0, log_dims=[1])
    labs = torch.stack([torch.rand(100).double() * 0.4 + 0.2, torch.rand(100).double() + 0.05], dim=1)
    head.fit_standardisation(labs, _geom(100) if geom_dim0 else None)
    raw = torch.randn(1, head.num_params)
    return head, raw


def test_density_normalised():
    """the density integrates to 1 over the labels (checks all the Jacobians)"""
    for geom_dim0 in [False, True]:
        head, raw = _head(geom_dim0)
        # support of 1/d with geometry: below sqrt(2) / wavelen = 1.443 for _geom(1)
        q = torch.linspace(1e-3, 1.44, 600)
        b = torch.exp(torch.linspace(-8, 3, 600))
        Q, Bg = torch.meshgrid(q, b, indexing="ij")
        labs = torch.stack([Q.ravel(), Bg.ravel()], dim=1)
        geom = _geom(1).repeat(len(labs), 1) if geom_dim0 else None
        p = head.log_prob(raw.repeat(len(labs), 1), labs, geom).exp().reshape(Q.shape).double()
        total = torch.trapezoid(torch.trapezoid(p, b.double(), dim=1), q.double()).item()
        assert abs(total - 1) < 0.02, (geom_dim0, total)


def test_marginal():
    """marginal over label 0 equals the joint integrated over label 1"""
    head, raw = _head(False)
    q = torch.tensor([0.3, 0.45])
    b = torch.exp(torch.linspace(-10, 4, 4000))
    joint = head.log_prob(raw.repeat(len(b), 1), torch.stack([q[0].repeat(len(b)), b], 1)).exp()
    marg = head.log_prob(raw, q[:1, None], dims=[0]).exp()
    assert abs(torch.trapezoid(joint, b).item() - marg.item()) < 1e-3 * max(marg.item(), 1)


def test_point_estimate_and_sample_shapes():
    head, raw = _head(True)
    raw = raw.repeat(5, 1)
    geom = _geom(5)
    assert head.point_estimate(raw, geom).shape == (5, 2)
    s = head.sample(raw, 7, geom)
    assert s.shape == (7, 5, 2) and torch.all(s[..., 1] > 0)
