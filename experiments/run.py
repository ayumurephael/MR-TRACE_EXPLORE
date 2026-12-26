"""Portable runner for all four frozen architecture families.

Example: python -m experiments.run transport --checkpoint PATH --csv PATH
Input labels are read only for the evaluation after the model has produced scores.
"""
import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import model
from model.slots import SlotAttention, outputs, metric
from model.vusgrid import grade_many
from .transport import Bridge
from .response import pullback, ResponseAttention
from .poly import Polyphase
from .poly_large import Polyphase as StreamedPolyphase

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("slotclean", "transport", "response", "poly")


def read_jobs():
    rows = json.loads((ROOT / "results/files.json").read_bytes())
    return {r[2]: r for r in rows}


def get_csv(path, row):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row[3]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
    raw = pd.read_csv(path).dropna().to_numpy()
    if raw.shape != (row[4], row[5]+1):
        raise ValueError(f"Unexpected dimensions: {path.name} {raw.shape}")
    return raw


def period(row):
    if row[6] >= 0:
        return row[6]
    # M development periods originally came from find_length_rank. Restore the logged values.
    with zipfile.ZipFile(ROOT / "results/transport/records.zip") as pack:
        return json.loads(pack.read(row[0]+"/"+row[2]+".json"))["period"]


@torch.inference_mode()
def build_readout(net, family, stream=False):
    m = net.backbone
    if family == "slotclean":
        branch = SlotAttention(m)
        return lambda x,y: outputs(x,y,branch)
    if family == "transport":
        return Bridge(m)
    if family == "poly":
        return (StreamedPolyphase if stream else Polyphase)(m)
    G = metric(m)
    H, J = pullback(m)
    I = torch.eye(8, device=G.device)
    return ResponseAttention(m, dict(iso=I, tok=G, atf=H, score=J,
                                     complement=2*I-H/torch.linalg.eigvalsh(H).max()))


@torch.inference_mode()
def evaluate(row, path, net, readout, args):
    part, task, name, sha, n, c, _, ref = row
    started = time.perf_counter()
    raw = get_csv(path, row)
    x = torch.as_tensor(raw[:,:-1], device=args.device, dtype=torch.float32)
    if args.native_dir:
        cache = args.native_dir / part / task / (path.stem + ".npy")
        native = np.load(cache, allow_pickle=False).reshape(-1)
    else:
        native = net.native(x).cpu().numpy()
    if native.shape != (n,) or not np.isfinite(native).all():
        raise ValueError(f"Invalid native scores for {name}")
    teacher = torch.as_tensor(native, device=args.device, dtype=torch.float32)
    scores = {k:v.cpu().numpy() for k,v in readout(x,teacher).items()}
    scores["baseline"] = native
    w = period(row)
    measures = grade_many(raw[:,-1].astype(int), scores, w)
    if args.native_dir and part == "eval" and abs(measures["baseline"]-ref) > 1e-7:
        raise ValueError("Cached VUS-PR differs from the archived reference")
    return dict(task=task, name=name, source=name.split("_")[1], sha=sha,
                period=w, n=n, c=c, measures=measures, seconds=time.perf_counter()-started,
                device=args.device, native_mode="cache" if args.native_dir else "forward")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=FAMILIES)
    p.add_argument("--checkpoint", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--csv", type=Path, help="One manifest CSV")
    mode.add_argument("--data", type=Path, help="Parent of TSB-AD-U and TSB-AD-M")
    p.add_argument("--split", choices=["dev","eval"], default="dev", help="Batch mode only")
    p.add_argument("--native-dir", type=Path, help="Optional original score cache, SPLIT/TASK/STEM.npy")
    p.add_argument("--device", default="cpu")
    p.add_argument("--stream", action="store_true", help="Polyphase memory-saving coherent reduction")
    p.add_argument("--out", type=Path, default=ROOT/"outputs")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = model.load(args.checkpoint, device=args.device)
    run = build_readout(net,args.family,args.stream)
    jobs = read_jobs()
    rows = [jobs[args.csv.name]] if args.csv else [r for r in jobs.values() if r[0]==args.split]
    for row in rows:
        path = args.csv or args.data/("TSB-AD-"+row[1])/row[2]
        record = evaluate(row, path, net, run, args)
        out = args.out / args.family / row[0]
        out.mkdir(parents=True,exist_ok=True)
        (out/(path.name+".json")).write_text(json.dumps(record,allow_nan=False),encoding="utf-8")
        print(path.name, len(record["measures"])-1, "controls", flush=True)


if __name__ == "__main__":
    main()
