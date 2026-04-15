import argparse
import json
import os
import random
import sys
import itertools
import shutil

if __package__ is None and __name__ == "__main__":
    # Allow running as a script: `python stgcnn_plus/optuna_tune.py`
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import optuna
import torch

from stgcnn_plus.models.wrapper import STGCNNPlus
from stgcnn_plus.train import (
    build_dataloader_from_txt_glob,
    eval_one_epoch,
    get_hparams,
    train_one_epoch,
)

K_CHOICES = [2, 3, 4]
MAMBA_LAYERS_CHOICES = [1, 2, 3]
HIDDEN_CHOICES = [128, 192, 256]
DIFFUSION_STEPS_CHOICES = [4, 6, 10]


def parse_args():
    parser = argparse.ArgumentParser(description="Optuna tuning for STGCNNPlus")
    parser.add_argument("--tag", default="optuna", help="Base tag for run directory")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per trial")
    parser.add_argument("--trials", type=int, default=3, help="Number of Optuna trials")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--w-diff", type=float, default=0.1)
    parser.add_argument("--device", default=None, help="cuda/cpu (default: auto)")
    parser.add_argument("--storage", default=None, help="Optuna storage URL (e.g., sqlite:///optuna.db)")
    parser.add_argument("--study-name", default="stgcnn_plus_optuna")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--viz", action="store_true", help="Save Optuna visualization HTML files")
    parser.add_argument("--dashboard", action="store_true", help="Print optuna-dashboard command")
    parser.add_argument("--grid", action="store_true", help="Exhaustive grid search over all combinations")
    parser.add_argument("--no-save-models", action="store_true", help="Disable saving per-trial model weights")
    parser.add_argument("--min-free-gb", type=float, default=1.0,
                        help="Minimum free disk space (GB) required to save a model; set <=0 to disable")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_header(log_file):
    header_text = (
        "epoch, loss, ADE, FDE, Smooth, Curv, Kin, Diff, "
        "val_loss, val_ADE, val_FDE, val_Smooth, val_Curv, val_Kin"
    )
    log_file.write(f"{header_text}\n")


def has_free_space(path, min_free_gb):
    if min_free_gb <= 0:
        return True
    try:
        usage = shutil.disk_usage(path)
        free_gb = usage.free / (1024 ** 3)
        return free_gb >= min_free_gb
    except Exception:
        # If we can't determine free space, don't block saving.
        return True


def objective(trial, args, base_dir):
    set_seed(args.seed + trial.number)

    hp = get_hparams()
    hp["k"] = trial.suggest_categorical("k", K_CHOICES)
    hp["mamba_layers"] = trial.suggest_categorical("mamba_layers", MAMBA_LAYERS_CHOICES)
    hp["hidden"] = trial.suggest_categorical("hidden", HIDDEN_CHOICES)
    hp["diffusion_steps"] = trial.suggest_categorical("diffusion_steps", DIFFUSION_STEPS_CHOICES)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    dl = build_dataloader_from_txt_glob(
        "ais/train/*.txt",
        Tin=hp["Tin"],
        Tpred=hp["Tpred"],
        batch_size=args.batch_size,
        shuffle=True,
    )
    dl_val = build_dataloader_from_txt_glob(
        "ais/val/*.txt",
        Tin=hp["Tin"],
        Tpred=hp["Tpred"],
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = STGCNNPlus(
        in_dim=hp["Fin"],
        hidden=hp["hidden"],
        k=hp["k"],
        heads=hp["heads"],
        tcn_layers=hp["tcn_layers"],
        mamba_layers=hp["mamba_layers"],
        pred_steps=hp["Tpred"],
        diffusion_steps=hp["diffusion_steps"],
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)

    trial_dir = os.path.join(base_dir, f"trial_{trial.number:03d}")
    os.makedirs(trial_dir, exist_ok=True)
    log_path = os.path.join(trial_dir, f"train_log_{args.tag}_t{trial.number:03d}.txt")
    best_path = os.path.join(trial_dir, f"best_{args.tag}_t{trial.number:03d}.pth")

    best_loss = float("inf")
    save_models = not args.no_save_models
    with open(log_path, "a", encoding="utf-8") as log_file:
        if os.path.getsize(log_path) == 0:
            write_header(log_file)

        for epoch in range(args.epochs):
            use_diffusion = epoch >= args.warmup_epochs
            w_diff = args.w_diff if use_diffusion else 0.0

            train_log = train_one_epoch(
                model,
                dl,
                optim,
                device,
                w_diff=w_diff,
                use_diffusion=use_diffusion,
            )
            val_log = eval_one_epoch(model, dl_val, device, use_diffusion=use_diffusion)

            if val_log["loss"] < best_loss:
                best_loss = val_log["loss"]
                if save_models:
                    try:
                        if not has_free_space(trial_dir, args.min_free_gb):
                            print(
                                f"Warning: free disk space below {args.min_free_gb} GB. "
                                "Skipping model save for this trial."
                            )
                            save_models = False
                        else:
                            torch.save(model.state_dict(), best_path)
                    except Exception as exc:
                        print(f"Warning: failed to save model to {best_path}: {exc}")
                        if "No space left on device" in str(exc):
                            save_models = False
                            print("Disabling further model saves for this trial due to disk full.")

            log_file.write(
                f"{epoch}, {train_log['loss']:.6f}, {train_log['ADE']:.6f}, {train_log['FDE']:.6f}, "
                f"{train_log['Smooth']:.6f}, {train_log['Curv']:.6f}, {train_log['Kin']:.6f}, "
                f"{train_log['Diff']:.6f}, {val_log['loss']:.6f}, {val_log['ADE']:.6f}, "
                f"{val_log['FDE']:.6f}, {val_log['Smooth']:.6f}, "
                f"{val_log['Curv']:.6f}, {val_log['Kin']:.6f}\n"
            )
            log_file.flush()

            trial.report(val_log["loss"], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return best_loss


def main():
    args = parse_args()
    base_dir = os.path.join("runs", args.tag)
    os.makedirs(base_dir, exist_ok=True)
    if args.storage is None and (args.viz or args.dashboard):
        args.storage = f"sqlite:///{os.path.join(base_dir, 'optuna.db')}"

    search_space = {
        "k": K_CHOICES,
        "mamba_layers": MAMBA_LAYERS_CHOICES,
        "hidden": HIDDEN_CHOICES,
        "diffusion_steps": DIFFUSION_STEPS_CHOICES,
    }
    sampler = None
    n_trials = args.trials
    if args.grid:
        sampler = optuna.samplers.GridSampler(search_space)
        n_trials = len(list(itertools.product(*search_space.values())))
        print(f"Grid search enabled: {n_trials} total trials.")

    pruner = optuna.pruners.MedianPruner(n_warmup_steps=max(1, args.epochs // 5))
    study = optuna.create_study(
        direction="minimize",
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=bool(args.storage),
        pruner=pruner,
        sampler=sampler,
    )
    if args.dashboard and args.storage:
        print("Optuna dashboard:")
        print(f"  optuna-dashboard {args.storage}")
    study.optimize(lambda trial: objective(trial, args, base_dir), n_trials=n_trials)

    best = {"value": study.best_value, "params": study.best_params}
    with open(os.path.join(base_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    print("Best value:", study.best_value)
    print("Best params:", study.best_params)
    if args.viz:
        try:
            from optuna.visualization import (
                plot_optimization_history,
                plot_param_importances,
                plot_parallel_coordinate,
                plot_slice,
            )
        except Exception as exc:
            print("Visualization requires plotly. Install with: pip install plotly")
            print(f"Visualization skipped: {exc}")
            return
        viz_dir = os.path.join(base_dir, "viz")
        os.makedirs(viz_dir, exist_ok=True)
        plot_optimization_history(study).write_html(os.path.join(viz_dir, "history.html"))
        plot_param_importances(study).write_html(os.path.join(viz_dir, "importances.html"))
        plot_parallel_coordinate(study).write_html(os.path.join(viz_dir, "parallel.html"))
        plot_slice(study).write_html(os.path.join(viz_dir, "slice.html"))


if __name__ == "__main__":
    main()
