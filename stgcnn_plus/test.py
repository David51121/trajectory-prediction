import argparse
import os
import torch
import matplotlib.pyplot as plt

from stgcnn_plus.models.wrapper import STGCNNPlus
from stgcnn_plus.losses.kinematics import LossBundle
from stgcnn_plus.train import build_dataloader_from_txt_glob, get_hparams



def to_global(local_xy, origin, heading):
    # local_xy: [B, N, T, 2], origin: [B, 2], heading: [B]
    # [B,1,1] to broadcast with [B,N,T]
    c = torch.cos(heading).view(-1, 1, 1)
    s = torch.sin(heading).view(-1, 1, 1)
    x = local_xy[..., 0] * c - local_xy[..., 1] * s + origin[:, 0].view(-1, 1, 1)
    y = local_xy[..., 0] * s + local_xy[..., 1] * c + origin[:, 1].view(-1, 1, 1)
    return torch.stack([x, y], dim=-1)


@torch.no_grad()
def visualize_batch(batch, pred_abs, gt_abs, max_agents=5):
    origin = batch['origin']
    heading = batch['heading']
    pos_hist = batch['pos_hist']
    pred_g = to_global(pred_abs, origin, heading)
    gt_g = to_global(gt_abs, origin, heading)
    hist_g = to_global(pos_hist, origin, heading)

    b = 0
    n_agents = min(hist_g.shape[1], max_agents)
    plt.figure(figsize=(6, 6))
    for n in range(n_agents):
        plt.plot(hist_g[b, n, :, 0].cpu(), hist_g[b, n, :, 1].cpu(), 'k-', linewidth=1)
        plt.plot(gt_g[b, n, :, 0].cpu(), gt_g[b, n, :, 1].cpu(), 'g--', linewidth=1)
        plt.plot(pred_g[b, n, :, 0].cpu(), pred_g[b, n, :, 1].cpu(), 'r-', linewidth=1)
    plt.title('Trajectories (global coordinates)')
    plt.legend(['History', 'GT Future', 'Pred Future'])
    plt.axis('equal')
    plt.grid(True)
    plt.show()

@torch.no_grad()
def test_one_epoch(model, dl, device, use_diffusion=False):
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

        # 和 train.py 里完全一致的前向过程
        pred_delta = model(batch['features'], batch['pos_hist'], batch['vel_hist'],
                           batch['sog_hist'], batch['cog_hist'], batch['dt_hist'],
                           use_diffusion=use_diffusion)

        start_pos = batch['pos_hist'][:, :, -1, :].unsqueeze(2)  # [B,N,1,2]
        pred_abs = start_pos + pred_delta.cumsum(dim=2)          # [B,N,Tpred,2]
        gt_abs = batch['future_abs']                             # [B,N,Tpred,2]

        loss, logs = loss_fn(pred_abs, gt_abs)

        sum_loss   += loss.item()
        sum_ADE    += logs['ADE']
        sum_FDE    += logs['FDE']
        sum_Smooth += logs['Smooth']
        sum_Curv   += logs['Curv']
        sum_Kin    += logs['Kin']
        n_steps    += 1

    if n_steps == 0:
        n_steps = 1

    return {
        'loss':   sum_loss   / n_steps,
        'ADE':    sum_ADE    / n_steps,
        'FDE':    sum_FDE    / n_steps,
        'Smooth': sum_Smooth / n_steps,
        'Curv':   sum_Curv   / n_steps,
        'Kin':    sum_Kin    / n_steps,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Test STGCNNPlus")
    parser.add_argument("--tag", default="default", help="Tag used for run folder naming")
    parser.add_argument("--ckpt", default="", help="Optional checkpoint path (overrides --tag)")
    parser.add_argument("--no-vis", action="store_true", help="Disable visualization")
    diff_group = parser.add_mutually_exclusive_group()
    diff_group.add_argument("--use-diffusion", dest="use_diffusion", action="store_true",
                            help="Enable diffusion during test")
    diff_group.add_argument("--no-diffusion", dest="use_diffusion", action="store_false",
                            help="Disable diffusion during test")
    parser.set_defaults(use_diffusion=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # 01. 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    # 02. 与 train.py 保持一致的超参数（如果你在 train 里改过，这里要同步）
    hp = get_hparams()
    Tin, Tpred = hp['Tin'], hp['Tpred']
    Fin = hp['Fin']
    hidden = hp['hidden']
    k = hp['k']
    heads = hp['heads']
    tcn_layers = hp['tcn_layers']
    mamba_layers = hp['mamba_layers']
    diffusion_steps = hp['diffusion_steps']

    # 03. 构建测试集 DataLoader
    dl_test = build_dataloader_from_txt_glob(
        "ais/test/*.txt",
        Tin=Tin,
        Tpred=Tpred,
        batch_size=32,
        shuffle=False,
    )

    # 04. 构建模型，并加载你保存的“最佳 loss”权重
    model = STGCNNPlus(
        in_dim=Fin,
        hidden=hidden,
        k=k,
        heads=heads,
        tcn_layers=tcn_layers,
        mamba_layers=mamba_layers,
        pred_steps=Tpred,
        diffusion_steps=diffusion_steps,
    ).to(device)

    # ⚠️ 按照 train.py ，跟随 tag 保存在 runs/{tag}/best_{tag}.pth
    ckpt_path = args.ckpt
    if not ckpt_path:
        ckpt_path = os.path.join("runs", args.tag, f"best_{args.tag}.pth")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    print(f"Loaded weights from {ckpt_path}")

    # 05. 在测试集上评估
    use_diffusion = args.use_diffusion if args.use_diffusion is not None else False
    metrics = test_one_epoch(model, dl_test, device, use_diffusion=use_diffusion)

    print("==== Test results on ais/test ====")
    print(f"Loss   : {metrics['loss']:.6f}")
    print(f"ADE    : {metrics['ADE']:.6f}")
    print(f"FDE    : {metrics['FDE']:.6f}")
    print(f"Smooth : {metrics['Smooth']:.6f}")
    print(f"Curv   : {metrics['Curv']:.6f}")
    print(f"Kin    : {metrics['Kin']:.6f}")

    # 06. Visualize one batch in global coordinates
    visualize = not args.no_vis
    if visualize:
        for batch in dl_test:
            for k in batch:
                batch[k] = batch[k].to(device)
            pred_delta = model(batch['features'], batch['pos_hist'], batch['vel_hist'],
                               batch['sog_hist'], batch['cog_hist'], batch['dt_hist'],
                               use_diffusion=use_diffusion)
            start_pos = batch['pos_hist'][:, :, -1, :].unsqueeze(2)
            pred_abs = start_pos + pred_delta.cumsum(dim=2)
            gt_abs = batch['future_abs']
            visualize_batch(batch, pred_abs, gt_abs, max_agents=5)
            break


if __name__ == "__main__":
    main()
