#!/usr/bin/env python3
"""Window + clip-event metrics (recall OR and clip-level FP)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
TR = ROOT.parent
WC = TR / "window_campaign"
for p in (TR, WC, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from campaign2_build_loaders import build_campaign2_datasets_and_loaders  # noqa: E402
from campaign2_metrics import (  # noqa: E402
    binary_window_metrics,
    event_level_from_pred,
    event_level_metrics,
    format_event_metrics_line,
)
from campaign2_paths import load_campaign2_config, models_dir  # noqa: E402
from campaign2_scoring import load_model_from_checkpoint  # noqa: E402


def _window_line(y: np.ndarray, pred: np.ndarray) -> str:
    m = binary_window_metrics(y, pred)
    return (
        f"win_rec={m['recall_pct']:.1f}% FP={m['fp_rate_pct']:.1f}% "
        f"(n_pos={m['n_pos']} n_neg={m['n_neg']} fp={m['fp']})"
    )


@torch.no_grad()
def _probs(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    ps, ys = [], []
    model.eval()
    for batch in loader:
        x, y = batch[0], batch[1]
        logits = model(x.to(device))
        p = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        ps.append(p)
        ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)


def _clip_flags(test_ds) -> tuple[list[str], list[bool]]:
    uids: list[str] = []
    flags: list[bool] = []
    for w in test_ds.windows:
        uids.append(w.clip_uid)
        flags.append(int(w.train_label) == 1)
    return uids, flags


def _report(
    name: str,
    y: np.ndarray,
    uids: list[str],
    wpos: list[bool],
    thr: float,
    *,
    probs: np.ndarray | None = None,
    pred: np.ndarray | None = None,
) -> None:
    if pred is None:
        assert probs is not None
        pred = probs >= thr
        ev = event_level_metrics(uids, wpos, probs.tolist(), thr)
    else:
        ev = event_level_from_pred(uids, wpos, pred)
    print(f"  {name}  {_window_line(y, pred)}", flush=True)
    print(f"    {format_event_metrics_line(ev)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Recall + FP a nivel ventana y clip (OR)")
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--exp-id", type=int, nargs="*", default=None, help="Modelos sueltos (default 49 53 11)")
    ap.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Ensembles tipo 49,53 (mean y AND)",
    )
    ap.add_argument("--threshold", type=float, nargs="+", default=[0.5, 0.8])
    args = ap.parse_args()

    cfg = load_campaign2_config()
    cell = str(cfg.get("default_cell_id"))
    exp_ids = list(args.exp_id or [49, 53, 11])
    pairs = args.pairs or (cfg.get("evaluation") or {}).get("ensemble_pairs", ["49,53", "11,49"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdir = models_dir(cell)

    print("[EVENT2] Montando test (una sola vez)…", flush=True)
    loaders, *_rest, summary = build_campaign2_datasets_and_loaders(
        data_root=Path(args.data_root).resolve(),
        cfg=cfg,
        batch_size=32,
        num_workers=0,
        augment_on_the_fly=False,
        cell_id=cell,
    )
    print(f"[EVENT2] test label_states={summary['label_states']['test']}", flush=True)

    test_ds = loaders["test"].dataset
    uids, wpos = _clip_flags(test_ds)

    prob_bank: dict[int, np.ndarray] = {}
    y_ref: np.ndarray | None = None
    for eid in sorted(set(exp_ids) | {int(x) for p in pairs for x in p.split(",")}):
        path = mdir / f"modelo_{eid:02d}.pt"
        if not path.is_file():
            print(f"[EVENT2] skip missing {path}", flush=True)
            continue
        model, _ = load_model_from_checkpoint(path, device, kind="window_native")
        p, y = _probs(model, loaders["test"], device)
        prob_bank[eid] = p
        y_ref = y
        del model

    if y_ref is None:
        raise SystemExit("No checkpoints scored")

    for thr in args.threshold:
        print(f"\n[EVENT2] === umbral {thr:.2f} ===", flush=True)
        for eid in exp_ids:
            if eid not in prob_bank:
                continue
            _report(f"solo {eid:02d}", y_ref, uids, wpos, thr, probs=prob_bank[eid])

        for pair in pairs:
            a, b = (int(x) for x in pair.split(","))
            if a not in prob_bank or b not in prob_bank:
                continue
            pa, pb = prob_bank[a], prob_bank[b]
            mean = (pa + pb) / 2.0
            print(f"  par {a:02d}+{b:02d}", flush=True)
            _report("    mean", y_ref, uids, wpos, thr, probs=mean)
            pred_and = (pa >= thr) & (pb >= thr)
            _report("    AND", y_ref, uids, wpos, thr, pred=pred_and)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())