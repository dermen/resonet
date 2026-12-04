"""
Mixture of Gaussians (MoG) posterior head: the network's last layer (fc2) outputs the parameters
of a K-component, full-covariance Gaussian mixture over the D selected labels (e.g. one_over_reso
and bg_scale), and training minimises the negative log-likelihood of the true labels.

The mixture lives in a standardised latent space, one coordinate per label:
  - label 0 with geometry (RESNet, --useGeom): log of the pixel radius r, which RESNetBase.forward
    maps to 1/d through the detector geometry, standardised (log, so no mass falls on r < 0)
  - labels listed as log labels: log(label), standardised
  - any other label: the label, standardised
log_prob includes the Jacobian of the label -> latent map, so it is a density over the labels
themselves, comparable between runs with and without geometry.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal


def geom_factors(y):
    """
    :param y: geometry tensor, as passed to RESNetBase.forward (batch x 4 or batch x 5)
    :return: c, wavelen where 2*theta = arctan(c * radius) (same convention as RESNetBase.forward)
    """
    if y.shape[-1] == 4:  # NEWWAY provide downsampling factor directly
        detdist, pixsize, wavelen, fact = y.T
    elif y.shape[-1] == 5:  # OLDWAY, geom is xdim+ydim
        detdist, pixsize, wavelen, xdim, _ = y.T
        fact = torch.where(xdim == 2463, 2., 4.).to(y.dtype)
    else:
        raise ValueError("unsupported y shape")
    return fact * pixsize / detdist, wavelen


def radius_to_inv_reso(r, y):
    """pixel radius -> 1/d, as in RESNetBase.forward"""
    c, wavelen = geom_factors(y)
    return 2 / wavelen * torch.sin(0.5 * torch.arctan(c * r))


def inv_reso_to_radius(q, y):
    """
    1/d -> pixel radius (inverse of radius_to_inv_reso)
    :return: radius, log|d radius / d q|
    """
    c, wavelen = geom_factors(y)
    # sin(theta); a flat detector only sees 2 theta < 90 deg, i.e. 1/d < sqrt(2) / wavelen
    s = (0.5 * wavelen * q).clamp(min=1e-6, max=0.7071)
    two_theta = 2 * torch.arcsin(s)
    r = torch.tan(two_theta) / c
    # dr/dq = wavelen / (c cos(theta) cos^2(2 theta))
    log_jac = torch.log(wavelen / c) - 0.5 * torch.log1p(-s ** 2) - 2 * torch.log(torch.cos(two_theta))
    return r, log_jac


class MoGHead(nn.Module):

    def __init__(self, ndim=1, num_comp=4, geom_dim0=False, log_dims=None, label_names=None):
        """
        :param ndim: number of labels D (columns of the label tensor)
        :param num_comp: number of mixture components K
        :param geom_dim0: label 0 is 1/d and is modelled as a log pixel radius through the geometry
        :param log_dims: indices of labels modelled in log space (labels must be > 0)
        :param label_names: optional names of the D labels (e.g. the --labelSel names), for inference
        """
        super().__init__()
        self.ndim = ndim
        self.num_comp = num_comp
        self.geom_dim0 = geom_dim0
        self.log_dims = sorted(log_dims or [])
        self.label_names = list(label_names) if label_names is not None else None
        assert not (geom_dim0 and 0 in self.log_dims)
        # latent standardisation, set from the training labels by fit_standardisation
        # (buffers so they are saved in the model state dict)
        self.register_buffer("loc", torch.zeros(ndim))
        self.register_buffer("scale", torch.ones(ndim))
        self.register_buffer("tril_rows", torch.tril_indices(ndim, ndim)[0], persistent=False)
        self.register_buffer("tril_cols", torch.tril_indices(ndim, ndim)[1], persistent=False)

    @property
    def config(self):
        """constructor kwargs; saved in the state dict (get_extra_state) so a model file can rebuild its head"""
        return {"ndim": self.ndim, "num_comp": self.num_comp, "geom_dim0": self.geom_dim0,
                "log_dims": list(self.log_dims), "label_names": self.label_names}

    def get_extra_state(self):
        return self.config

    def set_extra_state(self, state):
        for k in ("ndim", "num_comp", "geom_dim0", "log_dims"):
            if state[k] != self.config[k]:
                raise ValueError("MoGHead %s=%s, but the state dict has %s=%s" % (k, self.config[k], k, state[k]))
        self.label_names = state.get("label_names")

    @classmethod
    def from_state_dict(cls, state, prefix="prob_head.", **kwargs):
        """
        build a head from a model state dict (as saved by net.py)
        :param kwargs: head constructor kwargs, only needed for model files saved without the head config
        :return: the head, or None if the state dict has no head
        """
        if prefix + "loc" not in state:
            return None
        config = state.get(prefix + "_extra_state")
        if config is None:
            if "num_comp" not in kwargs:
                raise ValueError("model file has no MoG head config: pass num_comp, geom_dim0, log_dims")
            config = dict(kwargs, ndim=len(state[prefix + "loc"]))
        return cls(**config)

    @property
    def num_params(self):
        """number of network outputs: per component, a logit, D means and the D(D+1)/2 Cholesky entries"""
        D = self.ndim
        return self.num_comp * (1 + D + D * (D + 1) // 2)

    def _unscaled_latent(self, labels, geom=None):
        """labels -> latent before standardisation, and log|d latent / d labels| summed over labels"""
        cols = []
        log_jac = torch.zeros(labels.shape[0], device=labels.device, dtype=labels.dtype)
        for i in range(self.ndim):
            v = labels[:, i]
            if i == 0 and self.geom_dim0:
                if geom is None:
                    raise ValueError("geom_dim0 requires the geometry tensor")
                v, lj = inv_reso_to_radius(v, geom)
                log_jac = log_jac + lj - torch.log(v)
                v = torch.log(v)
            elif i in self.log_dims:
                log_jac = log_jac - torch.log(v)
                v = torch.log(v)
            cols.append(v)
        return torch.stack(cols, dim=1), log_jac

    @torch.no_grad()
    def fit_standardisation(self, labels, geom=None):
        """
        :param labels: training labels (N x D)
        :param geom: training geometry (N x 4 or 5), needed if geom_dim0
        """
        labels = torch.as_tensor(labels, dtype=torch.float64)
        if geom is not None:
            geom = torch.as_tensor(geom, dtype=torch.float64)
        z, _ = self._unscaled_latent(labels, geom)
        self.loc.copy_(z.mean(dim=0))
        self.scale.copy_(z.std(dim=0).clamp(min=1e-6))

    def to_latent(self, labels, geom=None):
        z, log_jac = self._unscaled_latent(labels, geom)
        return (z - self.loc) / self.scale, log_jac - torch.log(self.scale).sum()

    def from_latent(self, z, geom=None):
        v = z * self.scale + self.loc
        cols = []
        for i in range(self.ndim):
            if i == 0 and self.geom_dim0:
                cols.append(radius_to_inv_reso(torch.exp(v[:, 0]), geom))
            elif i in self.log_dims:
                cols.append(torch.exp(v[:, i]))
            else:
                cols.append(v[:, i])
        return torch.stack(cols, dim=1)

    def _params(self, raw):
        """network outputs (B x num_params) -> logits (B,K), means (B,K,D), scale_tril (B,K,D,D)"""
        B, K, D = raw.shape[0], self.num_comp, self.ndim
        raw = raw.float().reshape(B, K, -1)
        logits = raw[..., 0]
        means = raw[..., 1:1 + D].clamp(-20, 20)
        tril = torch.zeros(B, K, D, D, device=raw.device, dtype=raw.dtype)
        tril[..., self.tril_rows, self.tril_cols] = raw[..., 1 + D:]
        # diagonal: log-std, clamped like bresonet's MoGPosterior. The floor (std >= e^-6 of the
        # label's spread) matters for discrete labels: bg_scale takes only a few values
        # (sims/simulator.py), so without a floor the density on it can collapse to spikes
        diag = torch.diagonal(tril, dim1=-2, dim2=-1)
        tril = tril - torch.diag_embed(diag) + torch.diag_embed(diag.clamp(-6, 2).exp())
        return logits, means, tril

    def _mixture(self, raw, dims=None):
        logits, means, tril = self._params(raw)
        if dims is not None:  # marginal over a subset of labels
            cov = tril @ tril.transpose(-1, -2)
            cov = cov[..., dims, :][..., dims]
            means = means[..., dims]
            tril = torch.linalg.cholesky(cov)
        return MixtureSameFamily(Categorical(logits=logits), MultivariateNormal(means, scale_tril=tril))

    def log_prob(self, raw, labels, geom=None, dims=None):
        """
        :param raw: network outputs (B x num_params)
        :param labels: true labels (B x D), or (B x len(dims)) if dims is given
        :param geom: geometry (B x 4 or 5), needed if geom_dim0 and label 0 is scored
        :param dims: optionally score the marginal over these label indices only
            (e.g. dims=[0] on real data, which has a resolution label but no bg_scale)
        :return: log density of the labels (B,)
        """
        if dims is None or list(dims) == list(range(self.ndim)):
            z, log_jac = self.to_latent(labels.float(), geom)
            return self._mixture(raw).log_prob(z) + log_jac
        dims = list(dims)
        assert dims == sorted(dims)
        z, log_jac = self._sub(dims).to_latent(labels.float(), geom)
        return self._mixture(raw, dims).log_prob(z) + log_jac

    def _sub(self, dims):
        """a head over the labels `dims` only, sharing this head's standardisation"""
        sub = MoGHead(len(dims), self.num_comp, geom_dim0=self.geom_dim0 and dims[0] == 0,
                      log_dims=[j for j, i in enumerate(dims) if i in self.log_dims])
        sub = sub.to(self.loc.device)
        sub.loc.copy_(self.loc[dims])
        sub.scale.copy_(self.scale[dims])
        return sub

    def point_estimate(self, raw, geom=None):
        """
        mixture mean in latent space, mapped to label space (for 1/d through the geometry,
        for log labels through exp): used for the accuracy / correlation metrics
        :return: B x D
        """
        logits, means, _ = self._params(raw)
        z = (F.softmax(logits, dim=-1)[..., None] * means).sum(dim=1)
        return self.from_latent(z, geom)

    def sample(self, raw, n_samples, geom=None):
        """:return: n_samples x B x D label samples"""
        z = self._mixture(raw).sample((n_samples,))
        if geom is not None:
            geom = geom.repeat(n_samples, 1)
        return self.from_latent(z.reshape(-1, self.ndim), geom).reshape(n_samples, -1, self.ndim)


class MoGNLL:
    """loss: mean negative log-likelihood of the labels under the MoG head"""

    def __init__(self, head):
        self.head = head

    def __call__(self, raw, labels, geom=None, dims=None):
        return -self.head.log_prob(raw, labels, geom, dims).mean()

    def __repr__(self):
        return "MoGNLL()"
