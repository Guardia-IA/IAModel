#!/usr/bin/env python3
"""Corte 80/10/10 congelado y filtro sanity v1 para campaign_sanity.

El manifiesto se calcula una vez sobre todos los clips que el preflight ya
aceptó. Las dos celdas comparten ese corte: la celda con filtro se queda
solo con los que pasan; la otra entrena también los que fallan.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
import types
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CAMPAIGN_DIR = Path(__file__).resolve().parent
IAMODEL_DIR = CAMPAIGN_DIR.parents[2]
SANITY_DIR = IAMODEL_DIR / "sanity"
# El fps de meta.json es el de la cámara. No descarta clips: el train
# reescala el clip entero a 96 frames, igual que la campaña de 48 y 49.
SPLIT_POLICY = "pose_v1_keep_any_fps"


def _load_sanity():
    app = types.ModuleType("app")
    app.application = types.ModuleType("app.application")
    sys.modules.setdefault("app", app)
    sys.modules.setdefault("app.application", app.application)
    pilot_path = SANITY_DIR / "pilot_p1_stems.py"
    spec_p = importlib.util.spec_from_file_location("app.application.pilot_p1_stems", pilot_path)
    pilot_mod = importlib.util.module_from_spec(spec_p)
    sys.modules["app.application.pilot_p1_stems"] = pilot_mod
    assert spec_p.loader is not None
    spec_p.loader.exec_module(pilot_mod)
    sanity_path = SANITY_DIR / "sanity_pose.py"
    spec_s = importlib.util.spec_from_file_location("sanity_pose_campaign", sanity_path)
    sanity_mod = importlib.util.module_from_spec(spec_s)
    # dataclass busca el módulo en sys.modules. Si no está, revienta con
    # 'NoneType' object has no attribute '__dict__' y el plan no se escribe.
    sys.modules["sanity_pose_campaign"] = sanity_mod
    assert spec_s.loader is not None
    spec_s.loader.exec_module(sanity_mod)
    return sanity_mod.evaluate_sanity_pose, sanity_mod.SanityPoseConfig


def _uid_hash(uids: List[str]) -> str:
    blob = "\n".join(sorted(uids)).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _category_of(uid: str) -> int:
    parts = Path(uid).parts
    for part in parts:
        if part.isdigit():
            return int(part)
    return -1


def _resolve_npy(uid: str, roots: List[Path]) -> Optional[Path]:
    raw = Path(uid)
    if raw.is_file():
        return raw
    for root in roots:
        cand = root / uid
        if cand.is_file():
            return cand
    return None


def _read_fps(npy_path: Path) -> Optional[float]:
    for folder in (npy_path.parent, npy_path.parent.parent):
        meta_path = folder / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for key in ("fps", "video_fps", "frame_rate"):
            if meta.get(key) is None:
                continue
            try:
                fps = float(meta[key])
            except (TypeError, ValueError):
                continue
            if fps > 0:
                return fps
    return None


def _assign(records: List[Dict[str, Any]], train_ratio: float, val_ratio: float, seed: int) -> Dict[str, List[str]]:
    groups: Dict[Tuple[int, str], List[str]] = {}
    for rec in records:
        key = (int(rec["category"]), "pass" if rec["sanity_pass"] else "fail")
        groups.setdefault(key, []).append(str(rec["uid"]))
    rng = random.Random(int(seed))
    train: List[str] = []
    val: List[str] = []
    test: List[str] = []
    for key in sorted(groups):
        uids = sorted(groups[key])
        rng.shuffle(uids)
        n = len(uids)
        n_train = int(n * float(train_ratio))
        n_val = int(n * float(val_ratio))
        train.extend(uids[:n_train])
        val.extend(uids[n_train : n_train + n_val])
        test.extend(uids[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


def _evaluate_uids(uids: List[str], roots: List[Path], fps_target: float, fps_tol: float) -> List[Dict[str, Any]]:
    evaluate_sanity_pose, sanity_config_cls = _load_sanity()
    config = sanity_config_cls()
    records: List[Dict[str, Any]] = []
    reasons: Counter = Counter()
    n = len(uids)
    for i, uid in enumerate(uids, start=1):
        if i == 1 or i % 500 == 0 or i == n:
            print(f"  [sanity] {i}/{n}", flush=True)
        path = _resolve_npy(uid, roots)
        category = _category_of(uid)
        fps = _read_fps(path) if path is not None else None
        fps_near_target = (
            fps is not None and abs(fps - fps_target) / fps_target <= fps_tol
        )
        passed = False
        reason = "missing_npy"
        if path is not None:
            try:
                poses = np.load(path)
                ok, meta = evaluate_sanity_pose(poses, config=config)
                passed = bool(ok)
                reason = None if ok else str(meta.get("fail_reason") or "unknown")
            except Exception as exc:
                passed = False
                reason = f"load_error:{type(exc).__name__}"
        if reason:
            reasons[reason] += 1
        records.append(
            {
                "uid": uid,
                "category": category,
                "sanity_pass": bool(passed),
                "fail_reason": reason,
                "fps": fps,
                "fps_near_12": fps_near_target,
            }
        )
    off_fps = sum(1 for r in records if r.get("fps") is not None and not r.get("fps_near_12"))
    no_fps = sum(1 for r in records if r.get("fps") is None)
    print(
        "  [sanity] pass="
        f"{sum(1 for r in records if r['sanity_pass'])} "
        f"fail={sum(1 for r in records if not r['sanity_pass'])} "
        f"razones={dict(reasons)}",
        flush=True,
    )
    print(
        f"  [sanity] meta.json con fps distinto de {fps_target:g}: {off_fps}. "
        f"Sin fps: {no_fps}. No se descarta ninguno por fps.",
        flush=True,
    )
    return records


def write_sanity_report(master: Dict[str, Any], path: Path) -> None:
    """Informe legible: quién pasa el filtro, antes de que el train haga el corte."""
    records = list(master.get("records") or [])
    by_cat: Dict[int, List[Dict[str, Any]]] = {}
    reasons: Dict[str, int] = {}
    for rec in records:
        by_cat.setdefault(int(rec.get("category", -1)), []).append(rec)
        if not rec.get("sanity_pass") and rec.get("fail_reason"):
            reasons[str(rec["fail_reason"])] = reasons.get(str(rec["fail_reason"]), 0) + 1
    lines = [
        "SANITY POSE — resultado del preflight",
        f"manifiesto hash: {master.get('uid_set_hash')}",
        f"PASS {master.get('n_pass')}   FAIL {master.get('n_fail')}",
        "",
        "El train no vuelve a decidir el filtro.",
        "Lee esta lista: una celda con filtro solo entrena, valida y testa los PASS.",
        "Una celda sin filtro usa PASS y FAIL, en el mismo lado del corte.",
        "",
        f"{'cat':>4}  {'pass':>6}  {'fail':>6}  {'fail%':>6}",
    ]
    for cat in sorted(by_cat):
        rows = by_cat[cat]
        n_pass = sum(1 for r in rows if r.get("sanity_pass"))
        n_fail = len(rows) - n_pass
        pct = 100.0 * n_fail / len(rows) if rows else 0.0
        lines.append(f"{cat:4d}  {n_pass:6d}  {n_fail:6d}  {pct:5.1f}%")
    lines.append("")
    lines.append("Motivos de fallo:")
    for reason, n in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {n:6d}  {reason}")
    assigned = master.get("split_uids") or {}
    lines.append("")
    lines.append(
        "Corte común (antes de quitar los FAIL): "
        f"train {len(assigned.get('train') or [])} / "
        f"val {len(assigned.get('val') or [])} / "
        f"test {len(assigned.get('test') or [])}"
    )
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text, flush=True)
    print(f"  [sanity] informe → {path}", flush=True)


def assert_train_uses_preflight_sanity(plan: Dict[str, Any]) -> None:
    """El train solo acepta el corte que escribió el preflight. Si no cuadra, no arranca."""
    campaign = plan.get("campaign") or {}
    manifest = campaign.get("sanity_manifest")
    gate = bool(campaign.get("sanity_gate"))
    if not manifest:
        raise SystemExit(
            "[sanity] El plan no trae sanity_manifest. "
            "Vuelve a lanzar el preflight: sin esa lista el train no sabe quién pasó el filtro."
        )
    path = Path(str(manifest))
    if not path.is_file():
        raise SystemExit(f"[sanity] No está el manifiesto del preflight: {path}")
    master = json.loads(path.read_text(encoding="utf-8"))
    pass_uids = {str(r["uid"]) for r in master.get("records") or [] if r.get("sanity_pass")}
    fail_uids = {str(r["uid"]) for r in master.get("records") or [] if not r.get("sanity_pass")}
    split = plan.get("split_uids") or {}
    used = [str(u) for key in ("train", "val", "test") for u in (split.get(key) or [])]
    leaked = [u for u in used if u in fail_uids]
    unknown = [u for u in used if u not in pass_uids and u not in fail_uids]
    print("=" * 72)
    print(f"[sanity] TRAIN usa el preflight  {path}")
    print(f"[sanity] celda gate={'ON' if gate else 'OFF'}  método={plan.get('split_method')}")
    print(
        f"[sanity] preflight PASS={len(pass_uids)} FAIL={len(fail_uids)}  |  "
        f"en este plan train/val/test="
        f"{len(split.get('train') or [])}/"
        f"{len(split.get('val') or [])}/"
        f"{len(split.get('test') or [])}"
    )
    if gate:
        print(f"[sanity] FAIL colados en el plan: {len(leaked)} (tiene que ser 0)")
        if leaked or unknown or plan.get("split_method") != "sanity_category_x_pass_uid":
            raise SystemExit(
                "[sanity] La celda pide filtro y el corte no es el del preflight, "
                f"o hay {len(leaked)} clips FAIL y {len(unknown)} fuera del manifiesto. No entreno."
            )
        print("[sanity] OK: train, val y test son solo clips PASS del preflight.")
    else:
        print(f"[sanity] FAIL incluidos a propósito (celda sin filtro): {len(leaked)}")
        if plan.get("split_method") != "sanity_category_x_pass_uid":
            raise SystemExit("[sanity] El corte no viene del preflight de sanity. No entreno.")
        print("[sanity] OK: misma lista del preflight, PASS y FAIL.")
    print("=" * 72, flush=True)


def apply_sanity_split(plan: Dict[str, Any], config: Dict[str, Any], *, manifest_path: Path, cell: Dict[str, Any]) -> Dict[str, Any]:
    sanity = config.get("sanity") or {}
    if not sanity.get("enabled", False):
        return plan
    selection = config.get("selection") or {}
    split_uids = plan.get("split_uids") or {}
    all_uids = []
    for key in ("train", "val", "test"):
        all_uids.extend(str(u) for u in split_uids.get(key) or [])
    all_uids = sorted(set(all_uids))
    roots = [Path(p) for p in (plan.get("data_roots") or [])]
    if plan.get("data_root"):
        roots.append(Path(plan["data_root"]))
    digest = _uid_hash(all_uids)
    master: Optional[Dict[str, Any]] = None
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if loaded.get("uid_set_hash") == digest and loaded.get("policy") == SPLIT_POLICY:
                master = loaded
                print(f"  [sanity] manifiesto reutilizado: {manifest_path}")
            elif loaded.get("uid_set_hash") == digest:
                print(
                    "  [sanity] manifiesto viejo ignorado "
                    f"(política {loaded.get('policy')!r} ≠ {SPLIT_POLICY}). Se recalcula."
                )
        except (OSError, json.JSONDecodeError):
            master = None
    if master is None:
        print(f"  [sanity] evaluando {len(all_uids)} clips (poses crudas, NaN intactos)")
        records = _evaluate_uids(
            all_uids,
            roots,
            fps_target=float(sanity.get("fps_target", 12.0)),
            fps_tol=float(sanity.get("fps_tolerance", 0.05)),
        )
        usable = list(records)
        ratios = sanity.get("split_ratios") or {}
        assigned = _assign(
            usable,
            float(ratios.get("train", 0.8)),
            float(ratios.get("val", 0.1)),
            int(sanity.get("split_seed", 49)),
        )
        n_pass = sum(1 for r in records if r["sanity_pass"])
        n_fail = sum(1 for r in records if not r["sanity_pass"])
        ref_pass = sanity.get("reference_pass")
        ref_fail = sanity.get("reference_fail")
        if ref_pass is not None and int(ref_pass) != n_pass:
            print(
                f"  [sanity] AVISO: pases {n_pass} (preflight del 3 dic: {ref_pass}). "
                "El corte usa los clips que esta campaña puede cargar."
            )
        if ref_fail is not None and int(ref_fail) != n_fail:
            print(f"  [sanity] AVISO: fallos {n_fail} (preflight del 3 dic: {ref_fail}).")
        master = {
            "version": str(sanity.get("version", "v1")),
            "policy": SPLIT_POLICY,
            "uid_set_hash": digest,
            "n_pass": n_pass,
            "n_fail": n_fail,
            "records": records,
            "split_uids": assigned,
            "split_ratios": {
                "train": float(ratios.get("train", 0.8)),
                "val": float(ratios.get("val", 0.1)),
                "test": float(ratios.get("test", 0.1)),
            },
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  [sanity] manifiesto → {manifest_path}")
        write_sanity_report(master, manifest_path.with_name("sanity_gate_report.txt"))

    pass_uids = {str(r["uid"]) for r in master["records"] if r.get("sanity_pass")}
    assigned = master["split_uids"]
    gate = bool(cell.get("sanity_gate", False))
    filtered: Dict[str, List[str]] = {}
    for key in ("train", "val", "test"):
        uids = [str(u) for u in assigned.get(key) or []]
        if gate:
            uids = [u for u in uids if u in pass_uids]
        filtered[key] = uids
    plan["feature_contract"] = str(cell.get("feature_contract") or "v1")
    plan["split_uids"] = filtered
    plan["split_method"] = "sanity_category_x_pass_uid"
    plan["split_ratios"] = dict(master["split_ratios"])
    plan["seed"] = int(sanity.get("split_seed", 49))
    plan["sampler"] = {
        "positive_draw_rate": 0.20,
        "positive_category_share": (selection.get("positive_category_share") or {"6": 0.8, "14": 0.2}),
    }
    plan["selection"] = {
        "checkpoint_metric": selection.get("checkpoint_metric", "fpr_at_recall"),
        "target_recall": float(selection.get("target_recall", 0.80)),
        "patience": int(selection.get("patience", 6)),
        "smooth_epochs": int(selection.get("smooth_epochs", 3)),
        "epochs": int(selection.get("epochs", 30)),
        "lr": float(selection.get("lr", 1e-3)),
        "weight_decay": float(selection.get("weight_decay", 0.01)),
        "optimizer": selection.get("optimizer", "adamw"),
        "lr_schedule": selection.get("lr_schedule", "cosine"),
        "eta_min": float(selection.get("eta_min", 1e-5)),
        "seeds": [int(s) for s in (selection.get("seeds") or [1, 2, 3])],
        "replay_window_frames": int(selection.get("replay_window_frames", 96)),
        "replay_stride_frames": int(selection.get("replay_stride_frames", 48)),
        "augment": bool(selection.get("augment", False)),
        "augment_policy": selection.get("augment_policy") or "",
    }
    if not bool(selection.get("augment", False)):
        proposed = plan.get("proposed_category_augmentation") or {}
        cats = proposed.get("categories") or {}
        proposed["categories"] = {str(k): 0 for k in cats}
        proposed["mode"] = "none"
        plan["proposed_category_augmentation"] = proposed
        plan.setdefault("augmentation", {})["mode"] = "none"
    plan.setdefault("campaign", {})["sanity_gate"] = gate
    plan["campaign"]["sanity_manifest"] = str(manifest_path)
    plan["campaign"]["sanity_pass"] = int(master["n_pass"])
    plan["campaign"]["sanity_fail"] = int(master["n_fail"])
    print(
        "  [sanity] celda "
        f"{cell.get('id')} gate={'on' if gate else 'off'} "
        f"train/val/test="
        f"{len(filtered['train'])}/{len(filtered['val'])}/{len(filtered['test'])}"
    )
    return plan
