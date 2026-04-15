import torch
import torch.nn as nn
from ..models.utils import curvature_discrete


def ade(pred, gt):
    return torch.norm(pred - gt, dim=-1).mean()


def fde(pred, gt):
    return torch.norm(pred[:, :, -1] - gt[:, :, -1], dim=-1).mean()


def smooth_loss(pred):
    v = pred[:, :, 1:] - pred[:, :, :-1]
    a = v[:, :, 1:] - v[:, :, :-1]
    return v.abs().mean() * 0.1 + a.abs().mean() * 0.1


def curvature_loss(pred):
    B, N, T, _ = pred.shape
    kappa = curvature_discrete(pred.reshape(B * N, T, 2))
    return kappa.mean()


def kinematics_consistency(pred, gt, eps=1e-6):
    """
    pred: [B, N, T_pred, 2] predicted absolute trajectory
    gt  : [B, N, T_pred, 2] ground-truth future trajectory
    """
    v_pred = pred[:, :, 1:] - pred[:, :, :-1]
    v_gt = gt[:, :, 1:] - gt[:, :, :-1]
    if v_pred.shape[2] == 0:
        return pred.new_tensor(0.0)

    speed_pred = torch.sqrt((v_pred ** 2).sum(-1) + eps)
    speed_gt = torch.sqrt((v_gt ** 2).sum(-1) + eps)

    dir_pred = torch.atan2(v_pred[..., 1], v_pred[..., 0])
    dir_gt = torch.atan2(v_gt[..., 1], v_gt[..., 0])

    speed_term = (speed_pred - speed_gt).abs().mean()
    cos_term = 1 - torch.cos(dir_pred - dir_gt)
    return speed_term + cos_term.mean()


class LossBundle(nn.Module):
    def __init__(self, w_ade=1.0, w_fde=1.0, w_smooth=0.2, w_curv=0.1, w_kin=0.5):
        super().__init__()
        self.w_ade, self.w_fde = w_ade, w_fde
        self.w_smooth, self.w_curv = w_smooth, w_curv
        self.w_kin = w_kin

    def forward(self, pred_abs, gt_abs):
        l_ade = ade(pred_abs, gt_abs)
        l_fde = fde(pred_abs, gt_abs)
        l_sm = smooth_loss(pred_abs)
        l_cv = curvature_loss(pred_abs)
        l_kin = kinematics_consistency(pred_abs, gt_abs)
        total = (
            self.w_ade * l_ade
            + self.w_fde * l_fde
            + self.w_smooth * l_sm
            + self.w_curv * l_cv
            + self.w_kin * l_kin
        )
        logs = dict(
            ADE=l_ade.item(),
            FDE=l_fde.item(),
            Smooth=l_sm.item(),
            Curv=l_cv.item(),
            Kin=l_kin.item(),
        )
        return total, logs
