import numpy as np
import torch

from resonet.params import ARCHES
from resonet.utils.eval_model import load_model
from resonet.utils.mlp_fit import MLP
from resonet.utils.predict import ImagePredict
from resonet.utils.prob_head import MoGHead

HEAD_KW = dict(num_comp=3, geom_dim0=True, log_dims=[1])


def _save_prob_model(path, with_config=True):
    torch.manual_seed(0)
    head = MoGHead(2, label_names=["one_over_reso", "bg_scale"], **HEAD_KW)
    n = 100
    labels = torch.stack([torch.rand(n) * 0.4 + 0.2, torch.rand(n) + 0.5], dim=1)
    geom = torch.tensor([[200., 0.172, 1., 2463., 2527.]]).repeat(n, 1)
    head.fit_standardisation(labels, geom)
    model = ARCHES["res18"](nout=head.num_params, dev="cpu")
    model.prob_head = head
    model.raw_output = True
    state = {"module." + k: v for k, v in model.state_dict().items()}  # as saved under DDP
    if not with_config:
        state.pop("module.prob_head._extra_state")
    torch.save(state, path)
    return model.eval()


def test_load_prob_model(tmp_path):
    x = torch.rand(2, 1, 512, 512)
    y = torch.tensor([[200., 0.172, 1., 2463., 2527.]]).repeat(2, 1)
    for with_config in (True, False):
        path = str(tmp_path / ("model%d.nn" % with_config))
        orig = _save_prob_model(path, with_config)
        kw = None if with_config else HEAD_KW
        model = load_model(path, "res18", prob_head_kwargs=kw)
        assert model.prob_head.config == {**orig.prob_head.config,
                                          "label_names": orig.prob_head.label_names if with_config else None}
        assert torch.equal(model.prob_head.loc, orig.prob_head.loc)
        with torch.no_grad():
            assert torch.allclose(model(x, y), orig(x, y))


def test_image_predict_prob(tmp_path):
    path = str(tmp_path / "model.nn")
    _save_prob_model(path)
    P = ImagePredict(reso_model=path, reso_arch="res18")
    P.quads = [0, 1]
    P.xdim, P.ydim = 2463, 2527
    P.detdist_mm, P.pixsize_mm, P.wavelen_Angstrom = 200, 0.172, 1
    P._set_geom_tensor()
    np.random.seed(0)
    P._set_pixel_tensor(np.random.random((2527, 2463)).astype(np.float32))

    d = P.detect_resolution()
    assert np.isfinite(d) and d > 0
    for use_min in (True, False):
        post = P.resolution_posterior(n_samples=50, use_min=use_min)
        assert set(post) == {"reso", "bg_scale"}
        assert all(v.shape == (50,) for v in post.values())
        assert (post["reso"] > 0).all() and (post["bg_scale"] > 0).all()

    P.B_to_d_model = MLP(1, [10, 10]).eval()
    post = P.resolution_posterior(n_samples=50)
    assert post["reso"].shape == (50,) and np.isfinite(post["reso"]).all()
