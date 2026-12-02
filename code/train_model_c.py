# Owner: Ashutosh (model C) — the training recipe is shared with models A and B (Ziyi), so all three are comparable.
"""Train model C: VideoMAE-Small on real KTH clips + the generated clips that passed the quality check.

Model C uses exactly the same recipe as models A and B (same model, input, batch size, optimizer and number of
updates). Only the training data changes:

  A_real   real clips only, no augmentation                       (baseline, Ziyi)
  B_conv   real clips + RandAugment, crop, flip, temporal crop, MixUp (baseline, Ziyi)
  C_gen    B_conv + the 218 generated clips that passed QC          (SynthMotion, Ashutosh)

The checkpoint with the best VALIDATION accuracy is evaluated once on the held-out TEST people.

Commands (run from the code folder):
  python train_model_c.py train --seed 0                 train model C with seed 0 (needs an NVIDIA GPU)
  python train_model_c.py train --run B_conv --seed 0    train a baseline with the same recipe
  python train_model_c.py train --main-only              A, B and C with seeds 0, 1 and 2
  python train_model_c.py summary                        model C results from the saved runs (no GPU needed)
  python train_model_c.py train --seed 2 --diagnostic-dir ../results/training/diag
  python train_model_c.py diagnose --dir ../results/training/diag/C_gen_s2
                                                         seed 2 diagnosis: score every saved checkpoint

Training results go to results/training/runs/<run>_s<seed>/ (run_info.json + test_predictions.csv).
A finished run is skipped, so use --out <folder> to train again next to the saved runs.
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import PATHS, ROOT, center_crop_time, load_config, load_json, load_manifest, resolve_path, save_json, \
    set_seed

try:                                         # torch is only needed for training, not for `summary`
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
except ImportError:
    torch = None
    Dataset = object

TRAINING = ROOT / "training"
RUNS = TRAINING / "runs"
ORDER = ["walking", "jogging", "running"]     # row / column order of the confusion matrices on the slides

CONDITIONS = {
    #             spatial+temporal aug, mixup, synthetic, copy-paste
    "A_real":     dict(aug=False, mixup=False, synthetic=False, copypaste=False),
    "B_conv":     dict(aug=True, mixup=True, synthetic=False, copypaste=False),
    "C_gen":      dict(aug=True, mixup=True, synthetic=True, copypaste=False),
    "mixup_only": dict(aug=False, mixup=True, synthetic=False, copypaste=False),
    "copypaste":  dict(aug=False, mixup=False, synthetic=False, copypaste=True),
}


# ================================================================ data

class ClipDataset(Dataset):
    """Greyscale clips (T, 120, 160) -> VideoMAE input (16, 3, 224, 224), with optional augmentation."""

    def __init__(self, items, cfg, train=False, aug=False, copypaste=False):
        from torchvision.transforms import v2
        self.items, self.train, self.aug, self.copypaste = items, train, aug, copypaste
        self.n = cfg["clips"]["num_frames"]
        self.size = cfg["train"]["image_size"]
        h, w = cfg["clips"]["height"], cfg["clips"]["width"]
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.spatial = v2.Compose([
            v2.RandomResizedCrop((h, w), scale=(0.7, 1.0), ratio=(1.2, 1.45), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandAugment(num_ops=2, magnitude=9),
        ])
        if copypaste:  # backgrounds of TRAINING videos only
            train_videos = {it["clip_id"].rsplit("_w", 1)[0] for it in items if it["kind"] == "real"}
            self.plates = {v: np.load(PATHS["backgrounds"] / f"{v}.npy") for v in train_videos}

    def __len__(self):
        return len(self.items)

    def paste(self, frames, item):
        """Cut the actor out with the MediaPipe mask and paste them onto a different scenario's background."""
        import cv2
        masks = np.load(PATHS["pose"] / f"{item['clip_id']}.npz")["masks"]
        if masks.sum() == 0:
            return frames
        own = item["clip_id"].split("_")[2]
        options = [k for k in self.plates if k.split("_")[2] != own]
        bg = self.plates[options[np.random.randint(len(options))]]
        m = np.stack([np.clip(cv2.dilate(x, np.ones((3, 3), np.uint8)), 0, 1) for x in masks]).astype(np.float32)
        return (m * frames + (1 - m) * bg[None]).astype(np.uint8)

    def __getitem__(self, i):
        item = self.items[i]
        frames = np.load(resolve_path(item["path"]))
        if self.copypaste and self.train and item["kind"] == "real" and np.random.rand() < 0.5:
            frames = self.paste(frames, item)
        if self.aug and self.train and len(frames) > self.n:
            start = np.random.randint(0, len(frames) - self.n + 1)   # temporal crop
            frames = frames[start:start + self.n]
        else:
            frames = center_crop_time(frames, self.n)
        x = torch.from_numpy(np.ascontiguousarray(frames))[:, None].repeat(1, 3, 1, 1)  # (T, 3, H, W) uint8
        if self.aug and self.train:
            x = self.spatial(x)          # one set of random parameters for the whole clip
        x = x.float().div(255)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std, item["label"]


def real_items(df, split, scenarios=None):
    part = df[df.split == split]
    if scenarios and split != "test":
        part = part[part.scenario.isin(scenarios)]
    return [dict(clip_id=r.clip_id, path=r.path, label=int(r.label), kind="real") for r in part.itertuples()]


def synthetic_items(cfg, set_name, use_qc, ratio, fraction, n_real, seed, scenarios=None):
    """Generated clips for condition C: QC-accepted ones, at most `ratio` per real clip,
    or a `fraction` of the accepted pool (ablation). `scenarios` keeps only clips whose SOURCE
    came from those scenarios (domain-shift experiment)."""
    set_dir = PATHS["synthetic"] / set_name
    prov = pd.read_json(set_dir / "provenance.jsonl", lines=True)
    if use_qc:
        qc = pd.read_csv(set_dir / "qc.csv")
        prov = prov[prov.syn_id.isin(qc[qc.accepted].syn_id)]
    if scenarios:
        prov = prov[prov.source_clip_id.str.split("_").str[2].isin(scenarios)]
    want = int(round(fraction * len(prov))) if fraction else int(round(ratio * n_real))
    prov = prov.sample(n=min(want, len(prov)), random_state=seed)
    return [dict(clip_id=r.syn_id, path=r.path, label=int(r.label), kind="synthetic") for r in prov.itertuples()]


def predict(model, loader):
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(pixel_values=x.cuda()).logits
            probs.append(logits.float().softmax(-1).cpu())
    model.train()
    return torch.cat(probs).numpy()


# ================================================================ training

def train_one(cfg, run_name, condition, seed, out_root, synthetic_ratio=None, synthetic_fraction=None, use_qc=True,
              syn_set="animatediff", train_scenarios=None, diagnostic_dir=None):
    """Train one run with the shared recipe and test the best-validation checkpoint once."""
    from transformers import VideoMAEForVideoClassification, get_cosine_schedule_with_warmup

    # A diagnostic run writes elsewhere, so it can never mix with the reported runs.
    out_dir = (Path(diagnostic_dir) if diagnostic_dir else Path(out_root)) / f"{run_name}_s{seed}"
    if (out_dir / "run_info.json").exists():          # written last, so it marks a finished run
        print(f"skip (already done): {out_dir}  ->  use --out <new folder> to train again")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    tc = cfg["train"]
    cond = CONDITIONS[condition]
    df = load_manifest()
    classes = list(df.drop_duplicates("label").sort_values("label").action)

    train_items = real_items(df, "train", train_scenarios)
    n_real = len(train_items)
    n_syn = 0
    if cond["synthetic"]:
        ratio = tc["synthetic_ratio"] if synthetic_ratio is None else synthetic_ratio
        syn = synthetic_items(cfg, syn_set, use_qc, ratio, synthetic_fraction, n_real, seed, train_scenarios)
        n_syn = len(syn)
        train_items += syn

    labels = np.array([it["label"] for it in train_items])
    weights = 1.0 / np.bincount(labels)[labels]                 # class-balanced sampling
    total = tc["steps"] * tc["batch_size"]
    sampler = WeightedRandomSampler(weights, total, replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    train_ds = ClipDataset(train_items, cfg, train=True, aug=cond["aug"], copypaste=cond["copypaste"])
    workers = tc["num_workers"]
    train_dl = DataLoader(train_ds, batch_size=tc["batch_size"], sampler=sampler, drop_last=True,
                          num_workers=workers, pin_memory=tc["pin_memory"], persistent_workers=workers > 0)
    val_items, test_items = real_items(df, "val", train_scenarios), real_items(df, "test")
    val_dl = DataLoader(ClipDataset(val_items, cfg), batch_size=16)
    test_dl = DataLoader(ClipDataset(test_items, cfg), batch_size=16)
    val_y = np.array([it["label"] for it in val_items])

    model = VideoMAEForVideoClassification.from_pretrained(
        tc["model"], num_labels=len(classes), ignore_mismatched_sizes=True,
        id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)}).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = get_cosine_schedule_with_warmup(opt, int(tc["warmup_frac"] * tc["steps"]), tc["steps"])

    print(f"\n=== {out_dir.name}: {n_real} real + {n_syn} synthetic clips, {tc['steps']} updates ===")
    best = dict(acc=-1, step=0, state=None)
    curve = []
    t0 = time.time()
    for step, (x, y) in enumerate(train_dl, start=1):
        x, y = x.cuda(), y.cuda()
        target = F.one_hot(y, len(classes)).float()
        if cond["mixup"]:
            lam = float(np.random.beta(tc["mixup_alpha"], tc["mixup_alpha"]))
            perm = torch.randperm(x.size(0), device=x.device)
            x = lam * x + (1 - lam) * x[perm]
            target = lam * target + (1 - lam) * target[perm]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(pixel_values=x).logits
        loss = torch.sum(-target * F.log_softmax(logits.float(), dim=-1), dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            acc = float((predict(model, val_dl).argmax(1) == val_y).mean())
            curve.append(dict(step=step, loss=round(loss.item(), 4), val_acc=round(acc, 4)))
            print(f"  step {step:4d}  loss {loss.item():.3f}  val acc {acc:.3f}")
            if diagnostic_dir:                    # saving uses no random numbers, so training is unchanged
                torch.save(model.state_dict(), out_dir / f"step{step}.pt")
            if acc > best["acc"]:
                best = dict(acc=acc, step=step, state=copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}))
    train_sec = time.time() - t0

    model.load_state_dict(best["state"])
    probs = predict(model, test_dl)
    test = df[df.split == "test"].copy()
    test["pred"] = probs.argmax(1)
    for i, c in enumerate(classes):
        test[f"prob_{c}"] = probs[:, i].round(5)
    test[["clip_id", "person", "scenario", "action", "label", "pred"] + [f"prob_{c}" for c in classes]] \
        .to_csv(out_dir / "test_predictions.csv", index=False)
    test_acc = float((test.pred == test.label).mean())
    if seed in tc["save_checkpoint_seeds"] and run_name in cfg["experiments"]["main"] and not diagnostic_dir:
        model.save_pretrained(TRAINING / "models" / run_name)
    save_json(dict(run=run_name, condition=condition, seed=seed, n_real=n_real, n_synthetic=n_syn,
                   synthetic_ratio_actual=round(n_syn / n_real, 3), use_qc=use_qc, synthetic_set=syn_set,
                   train_scenarios=train_scenarios,
                   steps=tc["steps"], batch_size=tc["batch_size"], lr=tc["lr"], best_step=best["step"],
                   best_val_acc=best["acc"], test_acc=test_acc, train_seconds=round(train_sec, 1),
                   peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), curve=curve,
                   classes=classes), out_dir / "run_info.json")
    print(f"  best val {best['acc']:.3f} @ step {best['step']}  ->  TEST acc {test_acc:.3f}")
    del model, opt
    torch.cuda.empty_cache()


def train_main(argv):
    ap = argparse.ArgumentParser(prog="train_model_c.py train")
    ap.add_argument("--run", default="C_gen", help="C_gen (default) | A_real | B_conv | DS_<condition> | ablation name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--main-only", action="store_true", help="A_real, B_conv and C_gen with every seed in config.yaml")
    ap.add_argument("--all", action="store_true", help="main grid, domain-shift runs, then ablations")
    ap.add_argument("--out", default=str(RUNS), help="folder for the runs (default results/training/runs)")
    ap.add_argument("--diagnostic-dir", help="keep every checkpoint here; never used for reported runs")
    args = ap.parse_args(argv)
    if torch is None:
        sys.exit("PyTorch is not installed. See README, Option B, step 1.")
    if not torch.cuda.is_available():
        sys.exit("No NVIDIA GPU found (torch.cuda.is_available() is False). Training needs a GPU.")
    cfg = load_config()
    torch.backends.cuda.matmul.allow_tf32 = True
    ablations = {a["name"]: a for a in cfg["experiments"]["ablations"]}
    shift = cfg["experiments"]["domain_shift"]

    def launch(name, seed):
        if name in CONDITIONS:
            train_one(cfg, name, name, seed, args.out, diagnostic_dir=args.diagnostic_dir)
        elif name.startswith("DS_"):          # domain shift: outdoor scenarios only
            train_one(cfg, name, name[3:], seed, args.out, train_scenarios=shift["train_scenarios"])
        else:
            a = ablations[name]
            train_one(cfg, name, a["condition"], seed, args.out, a.get("synthetic_ratio"), a.get("synthetic_fraction"),
                      a.get("use_qc", True), a.get("synthetic_set", "animatediff"))

    if args.all or args.main_only:
        for seed in cfg["train"]["seeds"]:
            for name in cfg["experiments"]["main"]:
                launch(name, seed)
        if args.all:
            for seed in cfg["train"]["seeds"]:
                for name in shift["runs"]:
                    launch(f"DS_{name}", seed)
            for name in ablations:
                launch(name, 0)
    else:
        launch(args.run, args.seed)


# ================================================================ summary of the saved runs (no GPU)

def run_scores(folder):
    """Accuracy, macro-F1, recall per class and confusion matrix of one finished run."""
    info = load_json(folder / "run_info.json")
    pred = pd.read_csv(folder / "test_predictions.csv")
    classes = info["classes"]
    true = pred.action
    guess = pred.pred.map(dict(enumerate(classes)))
    f1s, recall = [], {}
    for c in classes:
        tp = ((guess == c) & (true == c)).sum()
        precision = tp / max((guess == c).sum(), 1)
        recall[c] = tp / max((true == c).sum(), 1)
        f1s.append(0.0 if tp == 0 else 2 * precision * recall[c] / (precision + recall[c]))
    confusion = pd.crosstab(true, guess).reindex(index=ORDER, columns=ORDER, fill_value=0)
    curve = sorted((p["val_acc"] for p in info["curve"]), reverse=True)
    n_val = int((load_manifest().split == "val").sum())
    return dict(run=info["run"], seed=info["seed"], test_clips=len(pred), test_acc=float((true == guess).mean()),
                macro_f1=float(np.mean(f1s)), **{f"recall_{c}": float(recall[c]) for c in ORDER},
                best_update=info["best_step"], best_val_acc=info["best_val_acc"],
                val_margin_clips=int(round((curve[0] - curve[1]) * n_val)),
                n_real=info["n_real"], n_synthetic=info["n_synthetic"]), confusion


def summary_main(argv):
    ap = argparse.ArgumentParser(prog="train_model_c.py summary")
    ap.add_argument("--runs", default=str(RUNS), help="folder holding <run>_s<seed> folders")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args(argv)
    runs = Path(args.runs)
    if not runs.exists():
        sys.exit(f"{runs} not found. Unpack the full results first: python -m zipfile -e results/full_results.zip results")
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for model in ("A_real", "B_conv", "C_gen"):
        for seed in seeds:
            folder = runs / f"{model}_s{seed}"
            if (folder / "run_info.json").exists():
                row, confusion = run_scores(folder)
                rows.append(row)
                if model == "C_gen":
                    confusion.to_csv(TRAINING / f"confusion_C_gen_s{seed}.csv")
    table = pd.DataFrame(rows)
    table.round(4).to_csv(TRAINING / "model_c_summary.csv", index=False)

    c = table[table.run == "C_gen"]
    print("\nModel C (C_gen) on the held-out test people, best-validation checkpoint of each seed:\n")
    print(c[["seed", "test_clips", "test_acc", "macro_f1", "recall_jogging", "best_update", "val_margin_clips",
             "n_real", "n_synthetic"]].round(4).to_string(index=False))
    print(f"\nMean ± sample SD over {len(c)} seeds:  accuracy {100 * c.test_acc.mean():.2f} ± {100 * c.test_acc.std():.2f} %"
          f"   macro-F1 {100 * c.macro_f1.mean():.2f} ± {100 * c.macro_f1.std():.2f} %")
    s2 = runs / "C_gen_s2"
    if s2.exists():
        _, confusion = run_scores(s2)
        print("\nSeed 2 confusion matrix (rows = true class, columns = predicted):")
        print(confusion.to_string())
        print(f"-> {confusion.loc['jogging', 'running']} of {confusion.loc['jogging'].sum()} jogging clips "
              f"predicted as running")
    diag = TRAINING / "diagnostics" / "C_gen_s2_by_update.csv"
    if diag.exists():
        d = pd.read_csv(diag)
        last = d.iloc[-1]
        print(f"\nSeed 2 diagnostic rerun: test accuracy {100 * last.test_acc:.1f}% at update {int(last['update'])} "
              f"(explains the run only; test accuracy never picks a checkpoint)")
    print("\nSaved", TRAINING / "model_c_summary.csv")


# ================================================================ seed 2 diagnosis

def diagnose_main(argv):
    """Score every saved checkpoint of a diagnostic run on validation AND test.

    This never changes a reported result: test accuracy only explains the run after the fact.
    Train the run first:  python train_model_c.py train --seed 2 --diagnostic-dir <folder>
    """
    ap = argparse.ArgumentParser(prog="train_model_c.py diagnose")
    ap.add_argument("--dir", required=True, help="folder holding step<N>.pt files, e.g. <folder>/C_gen_s2")
    args = ap.parse_args(argv)
    if torch is None:
        sys.exit("PyTorch is not installed. See README, Option B, step 1.")
    from transformers import VideoMAEForVideoClassification
    cfg = load_config()
    folder = Path(args.dir)
    df = load_manifest()
    classes = list(df.drop_duplicates("label").sort_values("label").action)
    jogging = classes.index("jogging")

    loaders, labels = {}, {}
    for split in ("val", "test"):
        items = real_items(df, split)
        loaders[split] = DataLoader(ClipDataset(items, cfg), batch_size=16)
        labels[split] = np.array([it["label"] for it in items])

    model = VideoMAEForVideoClassification.from_pretrained(
        cfg["train"]["model"], num_labels=len(classes), ignore_mismatched_sizes=True).cuda()

    rows = []
    for path in sorted(folder.glob("step*.pt"), key=lambda p: int(p.stem[4:])):
        model.load_state_dict(torch.load(path, map_location="cuda"))
        preds = {split: predict(model, loader).argmax(1) for split, loader in loaders.items()}
        is_jogging = labels["test"] == jogging
        rows.append(dict(update=int(path.stem[4:]), val_acc=float((preds["val"] == labels["val"]).mean()),
                         test_acc=float((preds["test"] == labels["test"]).mean()),
                         test_jogging_recall=float((preds["test"][is_jogging] == jogging).mean())))
    table = pd.DataFrame(rows).round(4)
    out = TRAINING / "diagnostics" / f"{folder.name}_by_update.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    chosen = table.loc[table.val_acc.idxmax()]
    print(f"Validation would choose update {int(chosen['update'])}: test accuracy {chosen.test_acc:.3f}")
    print("Saved", out)


COMMANDS = {"train": train_main, "summary": summary_main, "diagnose": diagnose_main}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])
