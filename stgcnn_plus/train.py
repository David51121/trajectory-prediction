import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from stgcnn_plus.models.wrapper import STGCNNPlus
from stgcnn_plus.losses.kinematics import LossBundle
from stgcnn_plus.dataset import TrajDataset
import numpy as np
from glob import glob
import os
import argparse


def collate(batch):
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in batch[0].keys()}


def load_scene_txt(path):
    data = np.loadtxt(path, dtype=np.float32)

    frames = data[:, 0].astype(int)
    mmsi = data[:, 1].astype(int)
    xs = data[:, 2]
    ys = data[:, 3]

    unique_frames = np.unique(frames)
    unique_mmsi = np.unique(mmsi)

    T = len(unique_frames)
    N = len(unique_mmsi)

    frame2idx = {f: i for i, f in enumerate(unique_frames)}
    mmsi2idx = {m: j for j, m in enumerate(unique_mmsi)}

    pos = np.zeros((T, N, 2), dtype=np.float32)

    for f, m, x, y in zip(frames, mmsi, xs, ys):
        ti = frame2idx[f]
        ni = mmsi2idx[m]
        pos[ti, ni, 0] = x
        pos[ti, ni, 1] = y

    return pos, unique_mmsi


def make_samples_from_scene(pos, Tin, Tpred):
    T, N, _ = pos.shape
    samples = []

    num_starts = T - (Tin + Tpred) + 1
    if num_starts <= 0:
        return samples

    for s in range(num_starts):
        pos_hist = pos[s : s + Tin]
        future_abs = pos[s + Tin : s + Tin + Tpred]

        pos_hist = np.transpose(pos_hist, (1, 0, 2))
        future_abs = np.transpose(future_abs, (1, 0, 2))

        # Scene-level local frame (translate + rotate)
        origin = pos_hist[:, -1, :].mean(axis=0, keepdims=True)
        pos_hist = pos_hist - origin
        future_abs = future_abs - origin

        if Tin >= 2:
            v_last = pos_hist[:, -1, :] - pos_hist[:, -2, :]
            v_mean = v_last.mean(axis=0)
            if (v_mean[0] ** 2 + v_mean[1] ** 2) > 1e-8:
                heading = np.arctan2(v_mean[1], v_mean[0])
            else:
                heading = 0.0
        else:
            heading = 0.0

        c = np.cos(heading)
        s = np.sin(heading)
        x = pos_hist[..., 0] * c + pos_hist[..., 1] * s
        y = -pos_hist[..., 0] * s + pos_hist[..., 1] * c
        pos_hist = np.stack([x, y], axis=-1)

        x = future_abs[..., 0] * c + future_abs[..., 1] * s
        y = -future_abs[..., 0] * s + future_abs[..., 1] * c
        future_abs = np.stack([x, y], axis=-1)

        vel_hist = np.zeros_like(pos_hist)
        vel_hist[:, 1:, :] = pos_hist[:, 1:, :] - pos_hist[:, :-1, :]

        sog_hist = np.linalg.norm(vel_hist, axis=-1, keepdims=True)

        cog_hist = np.arctan2(vel_hist[..., 1], vel_hist[..., 0])
        cog_hist = cog_hist[..., None].astype(np.float32)

        dt_hist = np.ones((N, Tin, 1), dtype=np.float32)

        d_sog = np.zeros_like(sog_hist)
        d_sog[:, 1:, :] = sog_hist[:, 1:, :] - sog_hist[:, :-1, :]

        d_cog = np.zeros_like(cog_hist)
        d_cog[:, 1:, :] = cog_hist[:, 1:, :] - cog_hist[:, :-1, :]

        features = np.concatenate([
            vel_hist,
            sog_hist,
            np.sin(cog_hist),
            np.cos(cog_hist),
            d_sog,
            np.sin(d_cog),
            np.cos(d_cog),
            dt_hist,
        ], axis=-1).astype(np.float32)

        sample = dict(
            features=features,
            pos_hist=pos_hist,
            vel_hist=vel_hist,
            sog_hist=sog_hist,
            cog_hist=cog_hist,
            dt_hist=dt_hist,
            future_abs=future_abs,
            origin=origin.squeeze(0).astype(np.float32),
            heading=np.array(heading, dtype=np.float32),
        )
        samples.append(sample)

    return samples


def build_dataloader_from_txt_glob(pattern, Tin, Tpred, batch_size, shuffle=True):
    paths = sorted(glob(pattern))
    all_samples = []
    for p in paths:
        pos, _ = load_scene_txt(p)
        scene_samples = make_samples_from_scene(pos, Tin, Tpred)
        all_samples.extend(scene_samples)

    if len(all_samples) == 0:
        raise ValueError(f"No samples found for pattern {pattern}")

    ds = TrajDataset(all_samples)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)
    return dl


def get_hparams():
    return dict(
        Tin=20,
        Tpred=30,
        Fin=9,
        hidden=128,
        k=12,
        heads=4,
        tcn_layers=4,
        mamba_layers=3,
        diffusion_steps=4,
    )


@torch.no_grad()
def eval_one_epoch(model, dl, device, use_diffusion=True):
    model.eval()
    loss_fn = LossBundle()
    sum_loss = 0.0
    sum_ADE = 0.0
    sum_FDE = 0.0
    sum_Smooth = 0.0
    sum_Curv = 0.0
    sum_Kin = 0.0
    n_steps = 0
    for batch in dl:
        for k in batch:
            batch[k] = batch[k].to(device)
        pred_delta, _, _ = model(
            batch['features'],
            batch['pos_hist'],
            batch['vel_hist'],
            batch['sog_hist'],
            batch['cog_hist'],
            batch['dt_hist'],
            return_aux=True,
            use_diffusion=use_diffusion,
        )
        start_pos = batch['pos_hist'][:, :, -1, :].unsqueeze(2)
        pred_abs = start_pos + pred_delta.cumsum(dim=2)
        gt_abs = batch['future_abs']

        loss, logs = loss_fn(pred_abs, gt_abs)
        sum_loss += loss.item()
        sum_ADE += logs['ADE']
        sum_FDE += logs['FDE']
        sum_Smooth += logs['Smooth']
        sum_Curv += logs['Curv']
        sum_Kin += logs['Kin']
        n_steps += 1
    if n_steps == 0:
        n_steps = 1
    return {
        'loss': sum_loss / n_steps,
        'ADE': sum_ADE / n_steps,
        'FDE': sum_FDE / n_steps,
        'Smooth': sum_Smooth / n_steps,
        'Curv': sum_Curv / n_steps,
        'Kin': sum_Kin / n_steps,
    }


def train_one_epoch(model, dl, optim, device, w_diff=1.0, use_diffusion=True):
    model.train()
    loss_fn = LossBundle()
    sum_loss = 0.0
    sum_ADE = 0.0
    sum_FDE = 0.0
    sum_Smooth = 0.0
    sum_Curv = 0.0
    sum_Kin = 0.0
    sum_Diff = 0.0
    n_steps = 0
    for batch in dl:
        for k in batch:
            batch[k] = batch[k].to(device)
        pred_delta, base_delta, cond = model(
            batch['features'],
            batch['pos_hist'],
            batch['vel_hist'],
            batch['sog_hist'],
            batch['cog_hist'],
            batch['dt_hist'],
            return_aux=True,
            use_diffusion=use_diffusion,
        )
        start_pos = batch['pos_hist'][:, :, -1, :].unsqueeze(2)
        pred_abs = start_pos + pred_delta.cumsum(dim=2)
        gt_abs = batch['future_abs']

        loss, logs = loss_fn(pred_abs, gt_abs)

        diff_loss = pred_abs.new_tensor(0.0)
        total_loss = loss
        if w_diff > 0.0 and use_diffusion:
            gt_delta = torch.zeros_like(base_delta)
            gt_delta[:, :, 0, :] = gt_abs[:, :, 0, :] - start_pos.squeeze(2)
            gt_delta[:, :, 1:, :] = gt_abs[:, :, 1:, :] - gt_abs[:, :, :-1, :]
            target_residual = gt_delta - base_delta.detach()
            diff_loss = model.diff_ref.loss(target_residual, cond)
            total_loss = loss + w_diff * diff_loss

        optim.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sum_loss += loss.item()
        sum_ADE += logs['ADE']
        sum_FDE += logs['FDE']
        sum_Smooth += logs['Smooth']
        sum_Curv += logs['Curv']
        sum_Kin += logs['Kin']
        sum_Diff += diff_loss.item()
        n_steps += 1
    if n_steps == 0:
        n_steps = 1
    return {
        'loss': sum_loss / n_steps,
        'ADE': sum_ADE / n_steps,
        'FDE': sum_FDE / n_steps,
        'Smooth': sum_Smooth / n_steps,
        'Curv': sum_Curv / n_steps,
        'Kin': sum_Kin / n_steps,
        'Diff': sum_Diff / n_steps,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train STGCNNPlus")
    parser.add_argument("--tag", default="default", help="Tag used for log file naming")
    parser.add_argument("--warmup-epochs", type=int, default=150, help="Epochs without diffusion")
    parser.add_argument("--finetune-epochs", type=int, default=0, help="Epochs with diffusion after warmup")
    parser.add_argument("--w-diff", type=float, default=0.1, help="Weight for diffusion loss")
    diff_group = parser.add_mutually_exclusive_group()
    diff_group.add_argument("--use-diffusion", dest="use_diffusion", action="store_true",
                            help="Force diffusion on for all epochs")
    diff_group.add_argument("--no-diffusion", dest="use_diffusion", action="store_false",
                            help="Force diffusion off for all epochs")
    parser.set_defaults(use_diffusion=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    hp = get_hparams()
    Tin, Tpred = hp['Tin'], hp['Tpred']
    Fin = hp['Fin']
    hidden = hp['hidden']
    best_loss = float('inf')

    batch_size = 32
    dl = build_dataloader_from_txt_glob(
        "ais/train/*.txt",
        Tin=Tin,
        Tpred=Tpred,
        batch_size=batch_size,
        shuffle=True,
    )
    dl_val = build_dataloader_from_txt_glob(
        "ais/val/*.txt",
        Tin=Tin,
        Tpred=Tpred,
        batch_size=batch_size,
        shuffle=False,
    )

    model = STGCNNPlus(
        in_dim=Fin,
        hidden=hidden,
        k=hp['k'],
        heads=hp['heads'],
        tcn_layers=hp['tcn_layers'],
        mamba_layers=hp['mamba_layers'],
        pred_steps=Tpred,
        diffusion_steps=hp['diffusion_steps'],
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)

    out_dir = os.path.join("runs", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"train_log_{args.tag}.txt")
    log_file = open(log_path, "a", encoding="utf-8")
    header_text = (
        "epoch, loss, ADE, FDE, Smooth, Curv, Kin, Diff, "
        "val_loss, val_ADE, val_FDE, val_Smooth, val_Curv, val_Kin"
    )
    if os.path.getsize(log_path) == 0:
        log_file.write(f"{header_text}\n")

    warmup_epochs = args.warmup_epochs
    finetune_epochs = args.finetune_epochs
    total_epochs = warmup_epochs + finetune_epochs

    for epoch in range(total_epochs):
        if args.use_diffusion is None:
            use_diffusion = epoch >= warmup_epochs
        else:
            use_diffusion = args.use_diffusion
        w_diff = args.w_diff if use_diffusion else 0.0
        log = train_one_epoch(model, dl, optim, device, w_diff=w_diff, use_diffusion=use_diffusion)
        val_log = eval_one_epoch(model, dl_val, device, use_diffusion=use_diffusion)

        if val_log['loss'] < best_loss:
            best_loss = val_log['loss']
            torch.save(model.state_dict(), os.path.join(out_dir, f"best_{args.tag}.pth"))
            print(">>> Saved new best model:", best_loss)

        print(f"Epoch {epoch:03d} | loss {log['loss']:.4f} | val {val_log['loss']:.4f}")

        log_file.write(
            f"{epoch}, {log['loss']:.6f}, {log['ADE']:.6f}, {log['FDE']:.6f}, "
            f"{log['Smooth']:.6f}, {log['Curv']:.6f}, {log['Kin']:.6f}, "
            f"{log['Diff']:.6f}, {val_log['loss']:.6f}, {val_log['ADE']:.6f}, "
            f"{val_log['FDE']:.6f}, {val_log['Smooth']:.6f}, "
            f"{val_log['Curv']:.6f}, {val_log['Kin']:.6f}\n"
        )
        log_file.flush()

    log_file.close()


if __name__ == "__main__":
    main()
