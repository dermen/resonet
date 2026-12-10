from argparse import ArgumentParser
from argparse import ArgumentDefaultsHelpFormatter as arg_formatter


def get_parser():
    parser = ArgumentParser(formatter_class=arg_formatter)
    parser.add_argument("ep", type=int, help="number of epochs")
    parser.add_argument("input", type=str, help="input training data h5 file")
    parser.add_argument("outdir", type=str, help="store output files here (will create if necessary)")
    parser.add_argument("--lr", type=float, default=0.000125, help="learning rate (important!)")
    parser.add_argument("--noDisplay", action="store_true", help="dont shot plots")
    parser.add_argument("--bs", type=int,default=16, help="batch size")
    parser.add_argument("--loss", type=str, choices=["L1", "L2", "BCE", "BCE2"], default="L1", help="loss function selector")
    parser.add_argument("--gpuid", type=int, help="device Id, pass a -1 in order to run on CPU", default=0)
    parser.add_argument("--saveFreq", type=int, default=10, help="how often to write the model to disk")
    parser.add_argument("--arch", type=str, choices=["le", "res18", "res50", "res34", "res101", "res152", "counter"],
                        default="res50", help="architecture selector")
    parser.add_argument("--loglevel", type=str, 
            choices=["debug", "info", "critical"], default="info", help="python logger level")
    parser.add_argument("--logfile", type=str, default="train.log", help="logfile, file basename only, like `log.txt`, will be written to outdir")
    parser.add_argument("--quickTest", action="store_true",help="train/test on 100 image")
    parser.add_argument("--labelName", type=str, default="labels", help="path to training labels (in input h5 file)")
    parser.add_argument("--imgsName", type=str, default="images", help="path to training images (in input h5 file)")
    parser.add_argument("--dropout", action="store_true")
    parser.add_argument("--weightDecay", default=0, type=float)
    parser.add_argument("--trainRange", type=int, nargs=2, default=None)
    parser.add_argument("--testRange", type=int, nargs=2, default=None)
    parser.add_argument("--momentum", type=float, default=0.9, help="momentum for SGD optimizer")
    parser.add_argument("--nesterov", action="store_true",
                        help="use nesterov momentum (SGD)")
    parser.add_argument("--damp", type=float, default=0, help="dampening (SGD)")
    # >>> CHAMIDK-EDIT OPTIMIZER-OPTION 2026-10-27 BEGIN
    parser.add_argument("--optimizer", type=str, choices=["sgd", "adam"], default="sgd",
                        help="optimizer (default: sgd, as in the paper). With adam, --momentum, --nesterov "
                             "and --damp are ignored; typical adam learning rates are ~1e-4 to 1e-3")
    # <<< CHAMIDK-EDIT OPTIMIZER-OPTION 2026-10-27 END
    parser.add_argument("--useSGNums", action="store_true", help="Along with each image data loaders will provide space group numbers (only used to oriMode=True fits)")
    parser.add_argument("--useGeom", action="store_true",
                        help="if geom is included as a dataset in the input file, use it for training")
    parser.add_argument("--error", type=float, default=0.07, help="the error threshold the model consider accurate")
    # >>> CHAMIDK-EDIT REL-ERROR 2026-11-19
    # >>> CHAMIDK-EDIT BATCH-LOG 2026-11-23
    parser.add_argument("--batchLog", type=int, default=0,
                        help="write the training loss of every Nth batch to <outdir>/batch_losses.csv (0 = off); "
                             "with several GPUs the loss is averaged over them")
    parser.add_argument("--batchCheckpoints", type=int, nargs="+", default=None,
                        help="in the FIRST epoch, save the model after these batch numbers as nety_ep1_batch<N>.nn; "
                             "0 = the starting (random) weights before any update")
    parser.add_argument("--batchCheckpointEpochs", type=int, default=1,   # CHAMIDK-EDIT BATCH-CKPT-EPOCHS 2026-12-01
                        help="save the --batchCheckpoints in this many epochs from the start (files "
                             "nety_ep<E>_batch<N>.nn); batch 0 is saved only in the first")
    # <<< CHAMIDK-EDIT BATCH-LOG 2026-11-23
    # >>> CHAMIDK-EDIT DIM-AUG 2026-11-29: dim the simulated TRAINING images (brightness augmentation)
    parser.add_argument("--dimRange", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                        help="dim each training image: photons x f, f drawn log-uniformly in [LO, HI] per image "
                             "(e.g. 0.01 1), then Poisson noise; images are sqrt(photons) so this squares, scales, "
                             "resamples and takes the sqrt again. Only training batches are dimmed; the simulated "
                             "test sets and the external/real test set are not. Default: off")
    parser.add_argument("--dimProb", type=float, default=1.0,
                        help="fraction of training images that get dimmed when --dimRange is set (default 1)")
    # <<< CHAMIDK-EDIT DIM-AUG 2026-11-29
    parser.add_argument("--relError", type=float, default=None,
                        help="count a prediction as accurate if its resolution d is within this fraction of the label's d "
                             "(e.g. 0.10 = 10%%), instead of the absolute --error cut; applies to every logged accuracy")
    parser.add_argument("--weights", type=str, choices=["IMAGENET1K_V2","IMAGENET1K_V1"],
                        help="whether use pretrained weights", default=None)
    parser.add_argument("--transform", action="store_true", help="whether use data augmentation")
    parser.add_argument("--labelSel", nargs="+", default=None,
                        help="optional list of names or numbers specifying labels. "
                             "If names are provided, this assumes the labels dataset in the hdf5 "
                             "input file has a `name` attribute set")
    parser.add_argument("--half", action="store_true", help="attempt to use half precision" )
    parser.add_argument("--oriMode", action="store_true", help="refine orientations using 6 param rot mat")
    parser.add_argument("--debugMode", action="store_true", help="run with detect_anaomly e.g. find NaNs in model/grad")
    parser.add_argument("--noEvalOnly", action="store_true", help="use model.train() mode during training after epoch1")
    parser.add_argument("--manualSeed", default=None, type=int, help="set to an integer in order to produce a reproducible training run")
    parser.add_argument("--kernelSize", type=int, default=7, help="Size of the resnet conv1 kernel (default=7)")
    parser.add_argument("--numFC", type=int, default=100, help="num FC 1")
    parser.add_argument("--testMaster", type=str, default=None, help="optional master file to read test examples. Inference will be tested against these data in addition to the training and validation sets")
    # >>> CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19 BEGIN
    parser.add_argument("--externalIsRealData", action="store_true",
                        help="--testMaster holds real (experimental) data, e.g. the SSRL benchmark file: use all 4 quadrants "
                             "(images_quads, best quadrant kept), only frames with in_aimless_range=1, no augmentation, and "
                             "the B-factor MLP resolution correction, as SSRL's run_ai.py does")
    parser.add_argument("--testLabelSel", nargs="+", default=None,
                        help="label name(s) to read from --testMaster (default: same as --labelSel), e.g. "
                             "one_over_reso_isigi or one_over_reso_cc12")
    # <<< CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19 END
    parser.add_argument("--probHead", action="store_true",
                        help="probabilistic head: fit a mixture-of-Gaussians posterior over all --labelSel labels "
                             "(NLL loss, --loss is ignored).")
    parser.add_argument("--numComp", type=int, default=8, help="number of mixture components (--probHead)")
    parser.add_argument("--probLogLabels", nargs="+", default=None,
                        help="names of --labelSel labels to model in log space (--probHead), e.g. bg_scale")
    return parser


import time
import os
import sys
import h5py
import numpy as np
import logging
from scipy.stats import pearsonr, spearmanr
import pylab as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryJaccardIndex
from torchvision import transforms

from resonet.utils import orientation
from resonet.params import ARCHES, LOSSES
from resonet.loaders import H5SimDataDset
from resonet.utils.prob_head import MoGHead, MoGNLL


def get_logger(filename=None, level="info", do_nothing=False):
    """
    :param filename: optionally log to a file
    :param level: logging level of the console (info, debug or critical)
        INFO: Confirmation that things are working as expected.
        DEBUG: Detailed information, typically of interest only when diagnosing problems
        CRITICAL: A serious error, indicating that the program itself may be unable to continue running.
    :param do_nothing: return a logger that doesnt actually log (for non-root processes)
    :return:
    """
    levels = {"info": 20, "debug": 10, "critical": 50}
    if do_nothing:
        logger = logging.getLogger()
        logger.setLevel(levels["critical"])
        return logger
    logger = logging.getLogger("resonet")
    logger.setLevel(levels["info"])

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(message)s"))
    console.setLevel(levels[level])
    logger.addHandler(console)

    if filename is not None:
        logfile = logging.FileHandler(filename)
        logfile.setFormatter(logging.Formatter("%(asctime)s >>  %(message)s"))
        logfile.setLevel(levels["info"])
        logger.addHandler(logfile)
    return logger


# >>> CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19 BEGIN
B_TO_D_MLP = "/home/sw/interceptor/resonet_models/bfactor_to_resolution.nn"   # same MLP as SSRL's run_ai.py --mlpmodel
_B_TO_D_CACHE = {}


def _get_b_to_d_mlp(dev):
    """the B-factor-to-resolution MLP on device `dev`, loaded once"""
    key = str(dev)
    if key not in _B_TO_D_CACHE:
        from resonet.utils.mlp_fit import CurveFitMLP
        _B_TO_D_CACHE[key] = CurveFitMLP.load_model(B_TO_D_MLP).to(dev).eval()
    return _B_TO_D_CACHE[key]
# <<< CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19 END


#def validate(input_tens, model, epoch, criterion, COMM=None, error=0.3):
def validate(input_tens, model, epoch, criterion, COMM=None, error=0.3, external_is_real_data=False,
             rel_error=None, label_is_inverse=True, #added new boolean flag; CHAMIDK-EDIT REL-ERROR 2026-11-19: rel_error
             prob_head=None):
    """
    tens is return value of tensorloader
    TODO make validation multi-channel (e.g. average accuracy over all labels)
    prob_head: utils.prob_head.MoGHead, if the model outputs MoG parameters. The loss is then the NLL,
        and the accuracy uses the posterior mean of the first (resolution) label only
    """
    logger = logging.getLogger("resonet")
    using_bce = str(criterion).startswith("BCE")
    ori_loss = criterion.__module__ == 'resonet.utils.orientation'
    use_sgnums = ori_loss and str(criterion) == "Loss()"

    total = 0
    nacc = 0  # number of accurate predictions
    all_lab = []
    all_pred = []
    all_loss = []
    all_loss_raw = []   # CHAMIDK-EDIT RAW-REAL-LOSS 2026-11-20: real-data loss before the B-factor MLP
    all_l1 = []  # prob_head: L1 of the posterior mean
    for i, tensors in enumerate(input_tens):
        data = (tensors[0],)
        labels = tensors[1]
        sgnums = None
        if len(tensors)==3:
            if not use_sgnums:
                data = data + (tensors[2],)
            else:
                sgnums = tensors[2]
        if COMM is None or COMM.rank==0:
            print("validation batch %d"% i,end="\r", flush=True)

        # >>> CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19 BEGIN
        # Original line (outside the rank-0 print block, so every MPI rank predicts):
        #   pred = model(*data)
        if external_is_real_data and data[0].dim() == 4 and data[0].shape[1] > 1:
            # real data stored as all quadrants per image (images_quads: batch x 4 x 512 x 512): run each
            # quadrant separately and keep the best one (largest 1/d = smallest d), as resonet
            # ImagePredict.detect_resolution(use_min=True) and the benchmark (--combine min) do
            x = data[0]
            nb, nq = x.shape[:2]
            x = x.reshape(nb * nq, 1, *x.shape[2:])
            rest = tuple(t.repeat_interleave(nq, dim=0) for t in data[1:])   # geometry: one copy per quadrant
            if prob_head is None:
                pred = model(x, *rest).reshape(nb, nq).max(dim=1, keepdim=True).values
            else:
                # keep the quadrant with the largest posterior-mean 1/d, and its posterior
                raw = model(x, *rest)
                best = prob_head.point_estimate(raw, *rest)[:, 0].reshape(nb, nq).argmax(dim=1)
                rows = torch.arange(nb, device=best.device) * nq + best
                raw = raw[rows]
                geom = rest[0][rows] if rest else None
        else:
            pred = model(*data)   # 1/d from the network (1/A)
            if prob_head is not None:
                raw, geom = pred, (data[1] if len(data) > 1 else None)
        if prob_head is not None:
            # real data has only the resolution label: score the marginal of label 0
            dims = [0] if labels.shape[1] < prob_head.ndim else None
            prob_loss = -prob_head.log_prob(raw, labels, geom, dims=dims).mean()
            pred = prob_head.point_estimate(raw, geom)[:, :labels.shape[1]].to(labels.dtype)
        if external_is_real_data:
            # CHAMIDK-EDIT RAW-REAL-LOSS 2026-11-20: also score the raw model output (no MLP) on the same images
            if not ori_loss and not using_bce and prob_head is None:
                all_loss_raw.append(criterion(pred.reshape(labels.shape), labels).item())
            # real data: use 1/d after the B-factor MLP, as resonet ImagePredict.d_from_MLP / SSRL's pipeline:
            # d = 1/pred -> B = 4 d^2 + 12 (Holton 2009) -> MLP -> d_mlp; prediction = 1/d_mlp
            mlp = _get_b_to_d_mlp(pred.device)
            d = 1 / pred.float().clamp(min=1e-3)          # guard against 1/d <= 0 (d would be infinite)
            pred = (1 / mlp(4 * d ** 2 + 12)).to(pred.dtype)
        # <<< CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19 END

        if len(pred.shape)==3 and not ori_loss:
            nbatch = pred.shape[0]
            pred = pred.reshape((nbatch, -1))
        if ori_loss:
            if sgnums is not None:
                loss_per = criterion(pred, labels, reduce=False, sgnums=sgnums)
            else:
                loss_per = criterion(pred, labels, reduce=False)
            loss = loss_per.mean()
        elif prob_head is not None:
            loss = prob_loss
            all_l1.append((pred - labels)[:, 0].abs().mean().item())
        else:
            loss = criterion(pred, labels)

        all_loss.append(loss.item())

        if using_bce:
            pred = torch.round(torch.sigmoid(pred))
        else:
            if ori_loss:
                # this is the ori_loss=True case
                errors = loss_per[:, None] * 180/np.pi #orientation.loss(pred, labels, reduce=False)[:,None]
            else:
                # >>> CHAMIDK-EDIT REL-ERROR 2026-11-19 BEGIN
                # Original lines:
                #   errors = (pred-labels).abs()
                #   is_accurate = errors < error
                if rel_error is not None:
                    # accurate = predicted resolution d within rel_error (e.g. 0.10 = 10%) of the label's d
                    p_, l_ = pred.float(), labels.float()
                    if label_is_inverse:   # values are 1/d: |d_pred - d_lab| / d_lab = |l/p - 1|
                        errors = (l_ / p_.clamp(min=1e-6) - 1).abs()
                    else:                  # values are d
                        errors = (p_ / l_ - 1).abs()
                else:
                    errors = (pred-labels).abs()
                # <<< CHAMIDK-EDIT REL-ERROR 2026-11-19 END
            is_accurate = errors < (rel_error if (rel_error is not None and not ori_loss) else error)
            if prob_head is not None:
                is_accurate = is_accurate[:, :1]   # accuracy of the resolution label only
            nacc += is_accurate.all(dim=1).sum().item()
            total += len(labels)

        all_lab += [[l.item() for l in labs.ravel()] for labs in labels]
        all_pred += [[p.item() for p in preds.ravel()] for preds in pred]

    if COMM is not None:
        all_lab = COMM.bcast(COMM.reduce(all_lab))
        all_pred = COMM.bcast(COMM.reduce(all_pred))
        all_loss = COMM.bcast(COMM.reduce(all_loss))
        all_loss_raw = COMM.bcast(COMM.reduce(all_loss_raw))   # CHAMIDK-EDIT RAW-REAL-LOSS 2026-11-20
        all_l1 = COMM.bcast(COMM.reduce(all_l1))
        nacc = COMM.bcast(COMM.reduce(nacc))
        total = COMM.bcast(COMM.reduce(total))

    all_lab = np.array(all_lab).T
    all_pred = np.array(all_pred).T

    if ori_loss:
        acc = nacc / total *100
        ave_loss = np.mean(all_loss) * 180 / np.pi  # convert to degrees
        logger.info("\taccuracy at Ep%d: %.2f%%" \
                    % (epoch+1, acc))
        return acc, ave_loss, all_lab, all_pred

    elif not using_bce:
        acc = nacc / total*100.
        # >>> CHAMIDK-EDIT NAN-GUARD 2026-10-23 BEGIN
        # pearsonr/spearmanr raise ValueError on NaN/inf predictions (training diverged),
        # which crashed the run before the checkpoint was saved. Log it and report nan instead.
        # Original lines:
        #   pears = [pearsonr(L,P)[0] for L,P in zip(all_lab, all_pred)]
        #   spears = [spearmanr(L,P)[0] for L,P in zip(all_lab, all_pred)]
        finite = np.all(np.isfinite(all_pred))
        if not finite:
            logger.critical("\tNaN/inf in predictions at Ep%d -- training has diverged" % (epoch+1))
        pears = [pearsonr(L,P)[0] if finite else np.nan for L,P in zip(all_lab, all_pred)]
        spears = [spearmanr(L,P)[0] if finite else np.nan for L,P in zip(all_lab, all_pred)]
        # <<< CHAMIDK-EDIT NAN-GUARD 2026-10-23 END
        logger.info("\taccuracy at Ep%d: %.2f%%" \
            % (epoch+1, acc))
        for pear, spear in zip(pears, spears):
            logger.info("\tpredicted-VS-truth: PearsonR=%.3f%%, SpearmanR=%.3f%%" \
                % (pear*100, spear*100))
        ave_loss = np.mean(all_loss)
        # >>> CHAMIDK-EDIT RAW-REAL-LOSS 2026-11-20: logged just before "Train loss=..., Test extern loss=..."
        if all_loss_raw:
            logger.info("\treal-data loss: raw (no MLP)=%.7f, with B-factor MLP=%.7f"
                        % (np.mean(all_loss_raw), ave_loss))
        # <<< CHAMIDK-EDIT RAW-REAL-LOSS 2026-11-20
        if all_l1:
            logger.info("\tNLL=%.5f, posterior-mean L1 (label 0, %s)=%.7f"
                        % (ave_loss, "with B-factor MLP" if external_is_real_data else "raw", np.mean(all_l1)))
        return acc, ave_loss, all_lab, all_pred
    else:
        acc = np.sum(all_pred == all_lab) / all_pred.shape[-1] * 100
        ave_loss = np.mean(all_loss)
        jaccard = BinaryJaccardIndex()(torch.tensor(all_pred), torch.tensor(all_lab))
        logger.info("\taccuracy at Ep%d: %.2f%%" \
                    % (epoch, acc))
        logger.info("\tpredicted-VS-truth: Jaccard=%.3f" % jaccard)
        return acc, ave_loss, all_lab, all_pred


def plot_acc(ax, idx, acc, epoch, starting_ep):
    lx, ly = ax.lines[idx].get_data()
    ax.lines[idx].set_data(np.append(lx, epoch+1),np.append(ly, acc) )
    if epoch == starting_ep:
        y1, y2 = acc*0.97,acc*1.03
    else:
        y1, y2 =  min(min(ly), acc)*0.97, max(max(ly), acc)*1.03
    if y2==y1:
        y2 += 1e-6
    ax.set_ylim(y1,y2)


def save_results_fig(outname, test_lab, test_pred):
    try:
        for i_prop in range(test_lab.shape[0]):
            plt.figure()
            plt.plot(test_lab[i_prop], test_pred[i_prop], '.')
            plt.title("Learned property %d"% i_prop)
            plt.xlabel("truth", fontsize=16)
            plt.ylabel("prediction", fontsize=16)
            plt.gca().tick_params(labelsize=12)
            plt.gca().grid(lw=0.5, ls="--")
            plt.subplots_adjust(bottom=.13, left=0.12, right=0.96, top=0.91)
            plt.savefig(outname.replace(".nn", "_results%d.png" % i_prop))
            plt.close()
    except:
        pass

    with h5py.File(outname.replace(".nn", "_predictions.h5"), "w") as h:
        h.create_dataset("test_pred",data= test_pred)
        h.create_dataset("test_lab", data=test_lab)


def set_ylims(ax):
    y1,y2 = min([min(axl.get_data()[1]) for axl in ax.lines])*0.97, \
            max([max(axl.get_data()[1]) for axl in ax.lines]) * 1.03
    if y1==y2:
        y2 += 1e-6
    ax.set_ylim(y1, y2)


def setup_subplots(title=""):
    fig, (ax0, ax1) = plt.subplots(nrows=2, ncols=1, figsize=(6.5,5.5))
    plt.suptitle(title, fontsize=16)
    ms=8  # markersize
    ax0.tick_params(labelsize=12)
    ax1.tick_params(labelsize=12)
    ax0.grid(1, ls='--')
    ax1.grid(1, ls='--')
    ax0.set_ylabel("loss", fontsize=16)
    ax0.set_xticklabels([])
    ax1.set_xlabel("epoch", fontsize=16)
    ax1.set_ylabel("score (%)", fontsize=16)
    ax1.plot([],[], "tomato", marker="s",ms=ms, label="test")
    ax1.plot([],[], "C0", marker="o", ms=ms,label="train")
    ax0.plot([],[], color='tomato',marker='s', ms=ms,lw=2, label="test")
    ax0.plot([],[], color='C0',marker='o', lw=2, ms=ms,label="train")
    ax0.plot([],[], "C2", marker="None",ms=ms, ls="None")
    plt.subplots_adjust(top=0.94,right=0.99,left=0.15, hspace=0.04, bottom=0.12)
    return fig, (ax0, ax1)
            

def update_plots(ax0,ax1, epoch):
    ax0.set_xlim(-0.5, epoch+0.5)
    ax1.set_xlim(-0.5, epoch+0.5)
    set_ylims(ax0)
    set_ylims(ax1)
    ax0.legend(prop={"size":12})
    ax1.legend(prop={"size":12})


# >>> CHAMIDK-EDIT OPTIMIZER-OPTION 2026-10-27 BEGIN
def make_optimizer(params, opt_name, lr, momentum=0.9, weight_decay=0, nesterov=False, damp=0):
    """
    :param params: model parameters
    :param opt_name: "sgd" or "adam" (momentum, nesterov and damp only apply to sgd)
    """
    if opt_name == "sgd":
        return optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov, dampening=damp)
    elif opt_name == "adam":
        return optim.Adam(params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError("unknown optimizer %s (choose sgd or adam)" % opt_name)
# <<< CHAMIDK-EDIT OPTIMIZER-OPTION 2026-10-27 END


# >>> CHAMIDK-EDIT DIM-AUG 2026-11-29
def _dim_images(x, dim_range, dim_prob=1.0):
    """
    Brightness augmentation for a batch of preprocessed images x (N, C, H, W), pixel = sqrt(photons):
    each image's photons are multiplied by f ~ log-uniform[lo, hi] (with probability dim_prob, else f = 1),
    resampled with Poisson noise, and returned as sqrt(photons) again. Pixels that were 0 (masked) stay 0.
    """
    lo, hi = float(min(dim_range)), float(max(dim_range))
    n = x.shape[0]
    shape = (n,) + (1,) * (x.dim() - 1)
    u = torch.rand(shape, device=x.device)
    f = torch.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
    xf = x.float()
    photons = torch.poisson(xf.clamp(min=0) ** 2 * f)
    out = torch.sqrt(photons).to(x.dtype)
    if dim_prob < 1:   # the images not chosen are left exactly as they were
        out = torch.where(torch.rand(shape, device=x.device) < dim_prob, out, x)
    return out
# <<< CHAMIDK-EDIT DIM-AUG 2026-11-29


def _train_iter(data, labels, model, criterion, optimizer, sgnums=None, prob_head=None):
    """
    :param data: data tensor
    :param labels: label tensor
    :param model: pytorch model
    :param criterion: pytorch loss
    :param optimizer: pytorch optimizer
    :param sgnums:
    :param prob_head: MoGHead, if criterion is its NLL (which needs the geometry)
    """

    ori_loss = criterion.__module__ == 'resonet.utils.orientation'
    optimizer.zero_grad()
    outputs = model(*data)
    if len(outputs.shape) == 3 and not ori_loss:
        nbatch = outputs.shape[0]
        outputs = outputs.reshape((nbatch, -1))
    if ori_loss:
        assert torch.all( torch.round(torch.linalg.det(outputs)) == 1).item()
    if ori_loss and sgnums is not None:
        loss = criterion(outputs, labels, sgnums=sgnums)
    elif prob_head is not None:
        loss = criterion(outputs, labels, data[1] if len(data) > 1 else None)
    else:
        loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    return outputs


def do_training(h5input, h5label, h5imgs, outdir,
         lr=1e-3, bs=16, max_ep=100, momentum=0.9,
         weight_decay=0, dropout=False,
         nesterov=False, damp=0,
         arch="res50", loss="L1", dev="cuda:0",
         logfile=None, train_start_stop=None, test_start_stop=None,
         loglevel="info",
         display=True, save_freq=10,
         label_sel=None, half_precision=False,
         title=None, COMM=None, ngpu_per_node=1, use_geom=False,
         error=0.3, weights=None, use_transform=False,
         cp=None, ori_mode=False, eval_mode_only=True, debug_mode=False,
         use_sgnums=False, manual_seed=None, kernel_size=7, num_fc=100, test_master=None,
         opt_name="sgd",  # CHAMIDK-EDIT OPTIMIZER-OPTION 2026-10-27: opt_name
         external_is_real_data=False, test_label_sel=None,  # CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19
         rel_error=None,  # CHAMIDK-EDIT REL-ERROR 2026-11-19
         batch_log=0, batch_checkpoints=None,  # CHAMIDK-EDIT BATCH-LOG 2026-11-23
         batch_ckpt_epochs=1,  # CHAMIDK-EDIT BATCH-CKPT-EPOCHS 2026-12-01
         dim_range=None, dim_prob=1.0,  # CHAMIDK-EDIT DIM-AUG 2026-11-29
         prob_head=False, num_comp=4, prob_log_labels=None):

    training_args = list(locals().items())
    # model and criterion choices
    assert loglevel in ["info", "debug", "critical"]
    if manual_seed is not None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        torch.manual_seed(manual_seed)
        torch.use_deterministic_algorithms(True)

    assert arch in ARCHES
    assert loss in LOSSES

    if logfile is None:
        logfile = "train.log"

    if train_start_stop is None:
        train_start, train_stop = 2000,15000
    else:
        train_start, train_stop = train_start_stop
    if test_start_stop is None:
        test_start, test_stop = 0, 2000
    else:
        test_start, test_stop = test_start_stop

    # make sure train/test sets dont intersect
    train_rng = range(train_start, train_stop)
    test_rng = range(test_start, test_stop)
    assert not set(train_rng).intersection(test_rng)
    ntest = test_stop - test_start
    ntrain = train_stop - train_start

    assert os.path.exists(h5input)
    if COMM is not None:
        # TODO: assert that e.g. slurm_init has been called (distributed.init_process_group)
        gpuid = COMM.rank % ngpu_per_node
        dev = "cuda:%d" % gpuid

    # Temporariliy define transform here
    if use_transform:
        transform = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(90),
                    ])
    else:
        transform = None

    common_args = {"dev":dev,"labels": h5label, "images": h5imgs,
                   "use_geom": use_geom, "label_sel": label_sel,
                   "half_precision": half_precision,
                   "use_sgnums": use_sgnums, "convert_to_float": True}

    all_imgs = H5SimDataDset(h5input,
                               start=0, stop=ntrain + ntest, transform=transform, **common_args)


    test_extern_imgs = None
    # >>> CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19 BEGIN
    # Original lines:
    #   if test_master:
    #       test_extern_imgs = H5SimDataDset(test_master, transform=transform,
    #                                 **common_args)
    if test_master:
        ext_args = dict(common_args)
        if test_label_sel is not None:   # label name(s) in the test master can differ from the training file
            ext_args["label_sel"] = test_label_sel
        ext_transform = transform
        keep_rows = None
        if external_is_real_data:
            ext_transform = None   # never augment real data
            with h5py.File(test_master, "r") as h5_:
                if "images_quads" in h5_:   # all 4 quadrants per image (best one kept in validate)
                    ext_args["images"] = "images_quads"
                lab_names_ = [n.decode() if isinstance(n, bytes) else n
                              for n in h5_[ext_args["labels"]].attrs.get("names", [])]
                if "in_aimless_range" in lab_names_:   # only the frames AIMLESS merged into the label
                    col_ = h5_[ext_args["labels"]][:, lab_names_.index("in_aimless_range")]
                    keep_rows = [int(r) for r in np.flatnonzero(col_ > 0.5)]
        test_extern_imgs = H5SimDataDset(test_master, transform=ext_transform, **ext_args)
        if external_is_real_data and (COMM is None or COMM.rank == 0):
            print("Real-data test set %s: images=%s, labels=%s, %s frames" % (
                test_master, ext_args["images"], ext_args["label_sel"],
                "all %d" % len(test_extern_imgs) if keep_rows is None
                else "%d merged of %d" % (len(keep_rows), len(test_extern_imgs))), flush=True)
        if keep_rows is not None:
            test_extern_imgs = torch.utils.data.Subset(test_extern_imgs, keep_rows)
    # <<< CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19 END

    print("Randomly splitting the datasets!")
    gen = torch.Generator().manual_seed(0)
    train_imgs, test_imgs = torch.utils.data.random_split(all_imgs, [ntrain, ntest], generator=gen)
    _, train_imgs_validate = torch.utils.data.random_split(train_imgs, [ntrain-ntest, ntest], generator=gen)

    nout = all_imgs.nlab
    if ori_mode:
        nout = 6  # assert label sel is r1 r2 r3 r4 r5 r6 r7 r8 r9

    head = None
    if prob_head:
        assert not ori_mode and arch != "counter"
        log_dims = []
        for name in prob_log_labels or []:
            if label_sel is None or name not in label_sel:
                raise ValueError("--probLogLabels %s is not in --labelSel" % name)
            log_dims.append(label_sel.index(name))
        # RESNets map their output through the geometry (a pixel radius -> 1/d), so with geometry the
        # head models label 0 as a radius; LeNet takes the geometry as extra features instead
        geom_dim0 = use_geom and arch.startswith("res")
        head = MoGHead(all_imgs.nlab, num_comp, geom_dim0=geom_dim0, log_dims=log_dims, label_names=label_sel)
        # standardise each latent label over the training split
        train_rows = np.sort(train_imgs.indices)
        with h5py.File(h5input, "r") as h5_:
            train_labs = h5_[h5label][()][train_rows][:, all_imgs.label_sel]
            train_geom = all_imgs.get_geom(h5_["geom"])[train_rows] if geom_dim0 else None
        head.fit_standardisation(train_labs, train_geom)
        head = head.to(all_imgs.dev)
        nout = head.num_params

    # instantiate model
    # TODO make geometry length a variable (for now its always [detdist, pixsize, wavelen, fastdim, slowdim]
    if arch=="counter":
        nety = ARCHES[arch]().to(all_imgs.dev)
    else:
        if cp is None:
            nety = ARCHES[arch](nout=nout, dev=all_imgs.dev, dropout=dropout, ngeom=5, weights=weights,
                                kernel_size=kernel_size, num_fc=num_fc)
            if head is not None:
                nety.prob_head = head
        else:
            nety = ARCHES[arch](nout=nout, dev="cpu", dropout=dropout, ngeom=5, weights=weights,
                                kernel_size=kernel_size, num_fc=num_fc)
            if head is not None:
                nety.prob_head = head.cpu()  # standardisation is restored from the checkpoint
                # checkpoints from before the head config was saved
                cp["model_state"].setdefault("prob_head._extra_state", head.config)
            nety.load_state_dict(cp["model_state"])
            nety = nety.to(all_imgs.dev)

    nety.ori_mode = ori_mode
    if head is not None:
        nety.raw_output = True   # the head applies the geometry (arches.RESNetBase.forward)
        head = nety.prob_head

    if COMM is not None:
        nety = torch.nn.SyncBatchNorm.convert_sync_batchnorm(nety)
        nety = nn.parallel.DistributedDataParallel(nety, device_ids=[gpuid], 
            find_unused_parameters= arch in ["le", "res50", "res34", "res18"])
    if half_precision:
        print("Moving model to half precision")
        nety = nety.half()

    criterion = LOSSES[loss]()
    if ori_mode:
        if use_sgnums:
            # we need to provide to data stuctures that were created in the datasets above
            criterion = orientation.Loss(sgop_table=all_imgs.ops_from_pdb,
                                         pdb_id_to_num=all_imgs.pdb_id_to_num,
                                         dev=all_imgs.dev)
        else:
            criterion = orientation.loss
    if head is not None:
        criterion = MoGNLL(head)
    # >>> CHAMIDK-EDIT OPTIMIZER-OPTION 2026-10-27 BEGIN
    # Original lines:
    #   optimizer = optim.SGD(nety.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov, dampening=damp )
    #   #optimizer = optim.Adam(nety.parameters(), lr=lr)
    optimizer = make_optimizer(nety.parameters(), opt_name, lr, momentum=momentum,
                               weight_decay=weight_decay, nesterov=nesterov, damp=damp)
    # <<< CHAMIDK-EDIT OPTIMIZER-OPTION 2026-10-27 END
    if cp is not None:
        optimizer.load_state_dict(cp["optimizer_state"])

    # setup recordkeeping
    if COMM is None or COMM.rank==0:
        if not os.path.exists(outdir):
            os.makedirs(outdir)
        logname = os.path.join(outdir, logfile)
        logger = get_logger(logname, loglevel)
        logger.info("==== BEGIN RESONET MAIN ====")
        cmdline = " ".join(sys.argv)
        logger.critical(cmdline)
    else:
        logger = get_logger(do_nothing=True)
    for arg_name, arg_val in training_args:
        arg_s = "%s=%s" % (arg_name, str(arg_val))
        logger.info("Training arg %s" % arg_s)

    logger.info("Training for %d outputs" % all_imgs.nlab)
    if head is not None:
        logger.info("MoG head: %d components, %d network outputs, label 0 %s, log labels %s"
                    % (num_comp, nout, "as log pixel radius" if head.geom_dim0 else "standardised", prob_log_labels))

    if COMM is None or COMM.rank==0:
        # optional plots
        if title is None:
            title = os.path.join(os.path.basename(os.path.dirname(h5input)), 
                        os.path.basename(h5input))
        #fig, (ax0, ax1) = setup_subplots(title)

    nety.train()
    mx_acc = 0

    shuffle = True
    train_sampler = train_validate_sampler = test_sampler = test_extern_sampler = None
    if COMM is not None:
        shuffle = None
        train_sampler = DistributedSampler(train_imgs, rank=COMM.rank, num_replicas=COMM.size)
        train_validate_sampler = DistributedSampler(train_imgs_validate) 
        test_sampler = DistributedSampler(test_imgs)
        if test_extern_imgs is not None:
            test_extern_sampler = DistributedSampler(test_extern_imgs)

    train_tens = DataLoader(train_imgs, batch_size=bs, shuffle=shuffle, 
                        sampler=train_sampler)
    train_tens_validate = DataLoader(train_imgs_validate, batch_size=bs, shuffle=shuffle, 
                        sampler=train_validate_sampler)
    test_tens = DataLoader(test_imgs, batch_size=bs, shuffle=shuffle, sampler=test_sampler)
    test_extern_tens = None
    if test_extern_imgs is not None:
        test_extern_tens = DataLoader(test_extern_imgs, batch_size=bs, shuffle=shuffle, sampler=test_extern_sampler) #changed to bs from 1
    nbatch = np.ceil((train_stop - train_start) / bs)
    if COMM is not None:
        nbatch = np.ceil((train_stop - train_start) / bs / COMM.size)

    starting_ep = 0
    if cp is not None:
        starting_ep = cp["epoch"]

    assert max_ep > starting_ep
    for epoch in range(starting_ep, max_ep, 1):
        if not eval_mode_only:
            nety.train()

        # <><><><><><><><
        #    Trainings 
        # <><><><><><><><>

        t0 = time.time()
        losses = []
        all_losses = []

        #if display and (COMM is None or COMM.rank==0):
        #    plt.draw()
        #    plt.pause(0.01)
        
        if COMM is not None:  # or if train_tens.sampler is not None
            train_tens.sampler.set_epoch(epoch)

        # >>> CHAMIDK-EDIT BATCH-LOG 2026-11-23: per-batch loss file and first-epoch checkpoints
        is_root = COMM is None or COMM.rank == 0
        if epoch == starting_ep and batch_checkpoints and 0 in batch_checkpoints and is_root:
            torch.save(nety.state_dict(), os.path.join(outdir, "nety_ep%d_batch0.nn" % (epoch + 1)))
        if batch_log and is_root and epoch == starting_ep:
            with open(os.path.join(outdir, "batch_losses.csv"), "w") as fh:
                fh.write("epoch,batch,loss\n")
        # <<< CHAMIDK-EDIT BATCH-LOG 2026-11-23

        for i, tensors in enumerate(train_tens):
            data = (tensors[0],)
            if dim_range is not None:   # CHAMIDK-EDIT DIM-AUG 2026-11-29: training batches only
                data = (_dim_images(tensors[0], dim_range, dim_prob),)
            labels = tensors[1]
            sgnums = None
            if len(tensors) == 3:
                if use_geom:
                    data = data + (tensors[2],)
                else:
                    sgnums = tensors[2]

            if COMM is None or COMM.rank==0:
                print("Training Epoch %d batch %d/%d" \
                    % (epoch+1, i+1, nbatch), flush=True)
            if debug_mode:
                with torch.autograd.detect_anomaly():
                    outputs = _train_iter(data, labels, nety, criterion, optimizer, sgnums, head)
            else:
                outputs = _train_iter(data, labels, nety, criterion, optimizer, sgnums, head)
            #print("Predictions are in the range %f-%f" % (outputs.min().item(), outputs.max().item() ) )
            # >>> CHAMIDK-EDIT BATCH-LOG 2026-11-23
            if batch_log and (i + 1) % batch_log == 0:
                with torch.no_grad():   # the loss of this batch, as used for the update (before the step)
                    _o = outputs.reshape(labels.shape) if outputs.numel() == labels.numel() else outputs
                    bl = criterion(_o, labels).item()
                if COMM is not None:
                    bl = COMM.allreduce(bl) / COMM.size
                if is_root:
                    with open(os.path.join(outdir, "batch_losses.csv"), "a") as fh:
                        fh.write("%d,%d,%.7f\n" % (epoch + 1, i + 1, bl))
            if epoch - starting_ep < batch_ckpt_epochs and batch_checkpoints and (i + 1) in batch_checkpoints \
                    and is_root:   # CHAMIDK-EDIT BATCH-CKPT-EPOCHS 2026-12-01: was epoch == starting_ep
                torch.save(nety.state_dict(), os.path.join(outdir, "nety_ep%d_batch%d.nn" % (epoch + 1, i + 1)))
            # <<< CHAMIDK-EDIT BATCH-LOG 2026-11-23

        ttrain = time.time()-t0
        if COMM is None or COMM.rank==0:
            print("Traing time: %.4f sec" % ttrain, flush=True)

        # <><><><><><><><
        #   Validation
        # <><><><><><><><>
        nety.eval()
        with torch.no_grad():
            logger.info("Computing test accuracy:")
            # >>> CHAMIDK-EDIT REL-ERROR 2026-11-19: relative accuracy (labels named one_over_* are 1/d)
            _inv = lambda sel: bool(sel) and all(isinstance(n, str) and n.startswith("one_over") for n in sel)
            if head is not None:   # accuracy uses label 0 only
                _inv = lambda sel, _f=_inv: _f(sel[:1] if sel else sel)
            acc, test_loss, test_lab, test_pred = validate(test_tens, nety, epoch, criterion, COMM, error=error,
                                                           rel_error=rel_error, label_is_inverse=_inv(label_sel),
                                                           prob_head=head)
            logger.info("Computing train accuracy:")
            train_acc,train_loss,_,_ = validate(train_tens_validate, nety, epoch, criterion, COMM, error=error,
                                                rel_error=rel_error, label_is_inverse=_inv(label_sel),
                                                prob_head=head)
            if test_extern_tens is not None:
                logger.info("Computing test-external accuracy:")
                ext_acc, test_ext_loss, _, _ = validate(test_extern_tens, nety, epoch, criterion, COMM, error=error,
                                                        external_is_real_data=external_is_real_data,  # CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19
                                                        rel_error=rel_error,
                                                        label_is_inverse=_inv(test_label_sel or label_sel),
                                                        prob_head=head)

            if test_extern_tens is not None:
                logger.info("Train loss=%.7f, Test loss=%.7f, Test extern loss=%.7f" % (train_loss, test_loss, test_ext_loss))
            else:
                logger.info("Train loss=%.7f, Test loss=%.7f" % (train_loss, test_loss))

            mx_acc = max(acc, mx_acc)

            #try:
            #    if COMM is None or COMM.rank==0:
            #        plot_acc(ax0, 0, test_loss, epoch, starting_ep)
            #        plot_acc(ax0, 1, train_loss, epoch, starting_ep)
            #        plot_acc(ax0, 2, train_loss, epoch, starting_ep)
            #        plot_acc(ax1, 0, acc, epoch, starting_ep)
            #        plot_acc(ax1, 1, train_acc, epoch, starting_ep)

            #        update_plots(ax0,ax1, epoch)

            #        if display:
            #            plt.draw()
            #            plt.pause(0.3)
            #except Exception as err:
            #    pass

        # <><><><><><><><
        #  End Validation
        # <><><><><><><><>

        # optional save
        if (epoch+1)%save_freq==0 and (COMM is None or COMM.rank==0):
            outname = os.path.join(outdir, "nety_ep%d.nn"%(epoch+1))
            torch.save(nety.state_dict(), outname)
            #plt.savefig(outname.replace(".nn", "_train.png"))
            #save_results_fig(outname, test_lab, test_pred)
            if True: #False:# save_cps:
                restart_file = outname.replace(".nn", ".chkpt")
                save_checkpoint(restart_file,
                                epoch, nety, optimizer, train_loss, training_args)

    # final save! 
    if COMM is None or COMM.rank==0:
        outname = os.path.join(outdir, "nety_epLast.nn")
        torch.save(nety.state_dict(), outname)
        #plt.savefig(outname.replace(".nn", "_train.png"))
        #save_results_fig(outname, test_lab, test_pred)
        restart_file = outname.replace(".nn", ".chkpt")
        save_checkpoint(restart_file,
                        epoch, nety, optimizer, train_loss, training_args)


def save_checkpoint(filename, epoch, model, optimizer, loss, args):
    for i_arg, (name, val) in enumerate(args):
        if isinstance(val, str):
            if os.path.isdir(val) or os.path.isfile(val):
                args[i_arg] = name, os.path.abspath(val)
        if name == "COMM":
            args[i_arg] = name, None

    torch.save({"epoch": epoch, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                'loss': loss, "args": args}, filename)


def main():
    parser = get_parser()
    args = parser.parse_args()
    train_start_stop = test_start_stop = None
    if args.quickTest:
        train_start_stop = 2000, 2100
        test_start_stop = 0, 100
    if args.trainRange is not None:
        train_start_stop = args.trainRange
    if args.testRange is not None:
        test_start_stop = args.testRange
    dev = "cuda:%d" % args.gpuid
    if args.gpuid == -1:
        dev = "cpu"
    do_training(args.input, args.labelName, args.imgsName, args.outdir,
                train_start_stop=train_start_stop,
                test_start_stop=test_start_stop,
                momentum=args.momentum,
                weight_decay=args.weightDecay, 
                nesterov=args.nesterov, damp=args.damp,
                dropout=args.dropout,
                lr=args.lr, bs=args.bs, max_ep=args.ep,
                arch=args.arch, loss=args.loss,
                dev=dev,
                logfile=args.logfile, loglevel=args.loglevel,
                label_sel=args.labelSel,
                half_precision=args.half,
                display=not args.noDisplay, save_freq=args.saveFreq,
                use_geom=args.useGeom, error=args.error, weights=args.weights,
                use_transform=args.transform, eval_mode_only=not args.noEvalOnly,
                ori_mode=args.oriMode, debug_mode=args.debugMode,
                use_sgnums=args.useSGNums, manual_seed=args.manualSeed, kernel_size=args.kernelSize, num_fc=args.numFC,
                test_master=args.testMaster,
                opt_name=args.optimizer,  # CHAMIDK-EDIT OPTIMIZER-OPTION 2026-10-27: opt_name
                external_is_real_data=args.externalIsRealData,
                test_label_sel=args.testLabelSel,  # CHAMIDK-EDIT REAL-DATA-VALIDATION 2026-11-19
                rel_error=args.relError,  # CHAMIDK-EDIT REL-ERROR 2026-11-19
                batch_log=args.batchLog, batch_checkpoints=args.batchCheckpoints,  # CHAMIDK-EDIT BATCH-LOG 2026-11-23
                batch_ckpt_epochs=args.batchCheckpointEpochs,  # CHAMIDK-EDIT BATCH-CKPT-EPOCHS 2026-12-01
                dim_range=args.dimRange, dim_prob=args.dimProb,  # CHAMIDK-EDIT DIM-AUG 2026-11-29
                prob_head=args.probHead, num_comp=args.numComp, prob_log_labels=args.probLogLabels)


if __name__ == "__main__":
    main()
