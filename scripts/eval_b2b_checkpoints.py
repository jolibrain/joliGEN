#!/usr/bin/env python3
"""Task-agnostic offline checkpoint evaluation CLI & watcher for B2B models.

Evaluates saved B2B checkpoints on:
  - Tier 1: paired fixed-seed masked reconstruction, perceptual (LPIPS/DISTS/DINO),
            radial FFT sharpness, SmartBrush mask quality, and 1-step temporal error.
  - Tier 2: continuous autoregressive rollout over N-frame video/sequence manifests
            with occlusion-aware optical-flow warping error (E_warp) and flicker (tLP).

Supports single-checkpoint evaluation, full epoch sweeps, and --watch mode
(local or remote over SSH/rsync) with live Visdom reporting.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import torch

JG_DIR = Path(__file__).resolve().parents[1]
if str(JG_DIR) not in sys.path:
    sys.path.insert(0, str(JG_DIR))

from data import create_dataloader, create_dataset
from util.b2b_eval import (
    B2BVisdomReporter,
    build_eval_options,
    discover_saved_epochs,
    evaluate_b2b_paired,
    evaluate_b2b_sequences,
    load_b2b_model_for_eval,
    write_leaderboard_csv,
)


def _sync_remote_checkpoints(
    remote_host,
    remote_checkpoint_dir,
    local_cache_dir,
    *,
    use_ema=True,
    sync_latest=False,
    min_age_seconds=20,
):
    """Rsync train_config.json and completed G_A checkpoints from a remote host."""
    local_dir = Path(local_cache_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_net_G_A_ema.pth" if use_ema else "_net_G_A.pth"

    # Query remote filenames with mtime via stdin so remote shells never mangle quoting.
    py_probe = (
        "import json, os, time\n"
        f"d = {str(remote_checkpoint_dir)!r}\n"
        "now = time.time()\n"
        "out = []\n"
        "for n in sorted(os.listdir(d)):\n"
        "    p = os.path.join(d, n)\n"
        "    if os.path.isfile(p):\n"
        "        st = os.stat(p)\n"
        "        out.append((n, st.st_size, now - st.st_mtime))\n"
        "print(json.dumps(out))\n"
    )
    res = subprocess.run(
        ["ssh", remote_host, "python3", "-"],
        input=py_probe,
        capture_output=True,
        text=True,
        check=True,
    )
    entries = json.loads(res.stdout)
    to_fetch = []
    for name, size, age in entries:
        if age < min_age_seconds or size <= 0:
            continue
        is_cfg = name in ("train_config.json", "train_opt.txt")
        is_epoch_ckpt = name.endswith(suffix) and name[: -len(suffix)].isdigit()
        is_latest_ckpt = sync_latest and name == f"latest{suffix}"
        if is_cfg or is_epoch_ckpt or is_latest_ckpt:
            local_file = local_dir / name
            if (
                not local_file.exists()
                or local_file.stat().st_size != size
                or is_latest_ckpt
            ):
                to_fetch.append(name)

    for name in to_fetch:
        src = f"{remote_host}:{str(Path(remote_checkpoint_dir) / name)}"
        dst = str(local_dir / name)
        subprocess.run(["rsync", "-az", "--partial", src, dst], check=True)
    return local_dir


def _load_existing_summaries(results_dir):
    summaries = []
    rdir = Path(results_dir)
    if not rdir.is_dir():
        return summaries
    for path in sorted(rdir.glob("epoch_*/summary.json")):
        try:
            summaries.append(json.loads(path.read_text()))
        except Exception:
            continue
    return summaries


def evaluate_one_epoch(
    checkpoint_dir,
    epoch,
    args,
    *,
    run_tier2=False,
):
    ckpt_dir = Path(checkpoint_dir).resolve()
    train_config_path = ckpt_dir / "train_config.json"
    if not train_config_path.is_file():
        raise FileNotFoundError(f"Missing train_config.json in {ckpt_dir}")

    use_ema = not args.raw
    suffix = "_net_G_A_ema.pth" if use_ema else "_net_G_A.pth"
    weights_path = ckpt_dir / f"{epoch}{suffix}"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint weights: {weights_path}")

    epoch_out_dir = Path(args.output_dir) / f"epoch_{epoch}"
    summary_path = epoch_out_dir / "summary.json"
    if summary_path.is_file() and not args.force:
        existing = json.loads(summary_path.read_text())
        if (not run_tier2) or (existing.get("tier2") is not None):
            return existing, None

    epoch_out_dir.mkdir(parents=True, exist_ok=True)
    opt = build_eval_options(
        train_config_path=train_config_path,
        checkpoint_dir=ckpt_dir,
        eval_dataroot=args.paired_dataroot,
        device=args.device,
        epoch=str(epoch),
        use_ema=use_ema,
        context_fraction=args.context_fraction,
        mask_precision_mode=args.mask_precision_mode,
        enable_dino=not args.no_dino,
        steps_list=args.steps,
    )
    model = load_b2b_model_for_eval(opt, epoch=str(epoch))
    dataset = create_dataset(opt, phase="test", name="")
    dataloader = create_dataloader(opt, 0, dataset, batch_size=1)

    tier1_report, visual_strips = evaluate_b2b_paired(
        model,
        dataloader,
        steps_list=args.steps,
        smartbrush_modes=args.smartbrush_modes,
        max_batches=args.max_paired_batches,
        seed=args.seed,
        num_visual_samples=args.num_visual_samples,
    )

    if visual_strips:
        for idx, strip in enumerate(visual_strips):
            Image.fromarray(strip).save(epoch_out_dir / f"sample_{idx:02d}.png")

    tier2_report = None
    if run_tier2 and args.sequence_manifest:
        tier2_report = evaluate_b2b_sequences(
            weights_path=weights_path,
            train_config_path=train_config_path,
            sequence_manifest_path=args.sequence_manifest,
            device=args.device,
            steps=int(args.tier2_steps),
            use_ema=False,  # weights_path already points directly to EMA or raw file
            smartbrush_mode=args.smartbrush_modes[0],
            seed=args.seed,
            output_dir=epoch_out_dir / "tier2",
            save_videos=args.save_videos,
            lpips_fn=getattr(model, "criterionLPIPS", None),
        )

    # Free GPU memory cleanly between epochs
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = OrderedDict(
        run_name=args.run_name or ckpt_dir.name,
        epoch=int(epoch) if str(epoch).isdigit() else str(epoch),
        weights_path=str(weights_path),
        use_ema=use_ema,
        mask_precision_mode=args.mask_precision_mode,
        context_fraction=(
            opt.data_online_creation_crop_context_fraction_range_A[0]
            if getattr(opt, "data_online_creation_crop_mode_A", "absolute")
            == "bbox_context"
            else None
        ),
        timestamp=datetime.now(timezone.utc).isoformat(),
        tier1=tier1_report,
        tier2=tier2_report,
    )
    if args.baseline_label:
        summary["baseline_label"] = args.baseline_label
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary, visual_strips


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint_dir",
        required=True,
        help="Local checkpoint directory (or local cache dir when --remote_host is set)",
    )
    parser.add_argument(
        "--remote_host",
        default="",
        help="Optional SSH host holding the live training checkpoints (e.g. neptune10t)",
    )
    parser.add_argument(
        "--remote_checkpoint_dir",
        default="",
        help="Checkpoint directory path on --remote_host",
    )
    parser.add_argument("--run_name", default="", help="Display name for leaderboard")
    parser.add_argument(
        "--epochs",
        nargs="+",
        default=["latest"],
        help="Epoch numbers (e.g. 5 10 20), 'latest', or 'all'",
    )
    parser.add_argument(
        "--paired_dataroot",
        required=True,
        help="Dataroot containing testA/paths.txt for Tier 1 paired evaluation",
    )
    parser.add_argument(
        "--sequence_manifest",
        default="",
        help="Optional JSON sequence manifest for Tier 2 continuous AR rollout eval",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory for per-epoch summary.json, visuals, videos, and leaderboard.csv",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--raw", action="store_true", help="Evaluate non-EMA weights")
    parser.add_argument("--steps", type=int, nargs="+", default=[2, 5])
    parser.add_argument(
        "--smartbrush_modes",
        nargs="+",
        default=["use_pred_only", "apply_pred"],
        choices=["use_pred_only", "apply_pred", "coarse_only"],
    )
    parser.add_argument(
        "--mask_precision_mode",
        default="bbox",
        choices=["bbox", "dilated", "exact"],
    )
    parser.add_argument("--context_fraction", type=float, default=None)
    parser.add_argument("--max_paired_batches", type=int, default=220)
    parser.add_argument("--num_visual_samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_dino", action="store_true")
    parser.add_argument("--tier2_steps", type=int, default=2)
    parser.add_argument(
        "--tier2_every_epochs",
        type=int,
        default=10,
        help="Run Tier 2 when epoch %% N == 0 (or on single explicit epoch runs if >0)",
    )
    parser.add_argument("--save_videos", action="store_true")
    parser.add_argument("--force", action="store_true")

    # Baseline + Visdom options
    parser.add_argument(
        "--baseline_json",
        nargs="*",
        default=[],
        help="One or more summary.json files from baseline models to plot as horizontal Visdom reference lines",
    )
    parser.add_argument(
        "--baseline_label",
        default="",
        help="Tag written into summary.json when generating a baseline summary",
    )
    parser.add_argument("--visdom_server", default="")
    parser.add_argument("--visdom_port", type=int, default=8097)
    parser.add_argument("--visdom_env", default="")
    parser.add_argument("--visdom_win_prefix", default="b2b_offline_eval")

    # Watch mode
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll_interval", type=int, default=180)
    parser.add_argument("--eval_latest", action="store_true")
    parser.add_argument("--min_ckpt_age", type=int, default=25)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_summaries = []
    for bp in args.baseline_json or []:
        if bp and Path(bp).is_file():
            baseline_summaries.append(json.loads(Path(bp).read_text()))

    reporter = None
    if args.visdom_server and args.visdom_env:
        reporter = B2BVisdomReporter(
            server=args.visdom_server,
            port=args.visdom_port,
            env=args.visdom_env,
            win_prefix=args.visdom_win_prefix,
        )

    def _run_cycle():
        ckpt_dir = Path(args.checkpoint_dir)
        if args.remote_host and args.remote_checkpoint_dir:
            ckpt_dir = _sync_remote_checkpoints(
                args.remote_host,
                args.remote_checkpoint_dir,
                ckpt_dir,
                use_ema=not args.raw,
                sync_latest=args.eval_latest,
                min_age_seconds=args.min_ckpt_age,
            )

        if args.watch or args.epochs == ["all"]:
            min_age = args.min_ckpt_age if args.watch else 0
            target_epochs = [
                str(ep)
                for ep in discover_saved_epochs(
                    ckpt_dir, use_ema=not args.raw, min_age_seconds=min_age
                )
            ]
            if args.eval_latest:
                suffix = "_net_G_A_ema.pth" if not args.raw else "_net_G_A.pth"
                latest_file = ckpt_dir / f"latest{suffix}"
                if (
                    latest_file.is_file()
                    and not target_epochs
                    and (
                        min_age <= 0
                        or (time.time() - latest_file.stat().st_mtime) >= min_age
                    )
                ):
                    target_epochs.append("latest")
        else:
            target_epochs = list(args.epochs)

        latest_strips = None
        latest_title = None
        ran_any = False

        for ep in target_epochs:
            run_tier2 = False
            if args.sequence_manifest:
                if not args.watch and args.epochs != ["all"]:
                    run_tier2 = True
                elif ep.isdigit() and args.tier2_every_epochs > 0:
                    run_tier2 = int(ep) % args.tier2_every_epochs == 0
            try:
                summary, strips = evaluate_one_epoch(
                    ckpt_dir, ep, args, run_tier2=run_tier2
                )
            except FileNotFoundError as exc:
                print(f"[skip epoch={ep}] {exc}", flush=True)
                continue
            if strips is not None:
                ran_any = True
                latest_strips = strips
                latest_title = (
                    f"{summary['run_name']} ep={ep} "
                    f"(GT | Input | CoarseMask | Steps {args.steps} | PredMask)"
                )
                primary = args.smartbrush_modes[0]
                t1 = summary["tier1"].get(primary, summary["tier1"].get("default", {}))
                s_first = str(args.steps[0])
                m = t1.get(s_first, {})
                print(
                    f"[eval] {summary['run_name']} epoch={ep} ({primary} {s_first}s): "
                    f"PSNR={m.get('masked_PSNR')} SSIM={m.get('SSIM')} "
                    f"LPIPS={m.get('LPIPS')} DISTS={m.get('DISTS')} DINO={m.get('DINO')} "
                    f"HF_dB={m.get('HF_deficit_dB')} mIoU={m.get('mask_IoU')} "
                    f"tMAE={m.get('temporal_difference_MAE')}",
                    flush=True,
                )
                if summary.get("tier2"):
                    t2 = summary["tier2"]
                    print(
                        f"[eval-tier2] epoch={ep}: E_warp={t2.get('E_warp')} "
                        f"drift={t2.get('E_warp_drift_ratio')} tLP={t2.get('tLP')}",
                        flush=True,
                    )
                # Persist leaderboard and update Visdom immediately after each epoch
                summaries = _load_existing_summaries(out_dir)
                all_rows = list(baseline_summaries) + summaries
                write_leaderboard_csv(all_rows, out_dir / "leaderboard.csv")
                if reporter is not None:
                    reporter.publish(
                        summaries,
                        baseline_summaries=baseline_summaries,
                        primary_mode=args.smartbrush_modes[0],
                        steps_list=args.steps,
                        sample_strips=latest_strips,
                        sample_title=latest_title,
                    )

        summaries = _load_existing_summaries(out_dir)
        all_rows = list(baseline_summaries) + summaries
        write_leaderboard_csv(all_rows, out_dir / "leaderboard.csv")

        if reporter is not None and not ran_any and not args.watch:
            reporter.publish(
                summaries,
                baseline_summaries=baseline_summaries,
                primary_mode=args.smartbrush_modes[0],
                steps_list=args.steps,
                sample_strips=latest_strips,
                sample_title=latest_title,
            )
        return ran_any

    if not args.watch:
        _run_cycle()
        return

    print(
        f"[watch] Polling every {args.poll_interval}s "
        f"(remote={args.remote_host or 'local'}, visdom={args.visdom_server}:{args.visdom_port}/{args.visdom_env})",
        flush=True,
    )
    published_initial = False
    while True:
        try:
            ran = _run_cycle()
            if (
                not published_initial
                and not ran
                and reporter is not None
                and baseline_summaries
            ):
                reporter.publish(
                    _load_existing_summaries(out_dir),
                    baseline_summaries=baseline_summaries,
                    primary_mode=args.smartbrush_modes[0],
                    steps_list=args.steps,
                )
            published_initial = True
        except Exception as exc:
            print(f"[watch] cycle error: {exc}", flush=True)
        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
