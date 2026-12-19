"""
Train one classifier: judges (B2–B4), CAS models (F1), and every downstream condition (G).

  # judge / benchmark reproduction
  python -m spl.cls.train --arch effv2s --norm global --seed 0 --epochs 30 --weighting published \
      --specaug --out checkpoints/v2/judges/effv2s_s0.pt
  # downstream: generative augmentation with a filter's per-sample weights
  python -m spl.cls.train ... --syn data/v2/syn/otcfm_s0_k0.npz --syn-weights data/v2/filters/<f>.npy
  # CAS: synthetic only
  python -m spl.cls.train ... --syn data/v2/syn/<cache>.npz --syn-only

Selection: best epoch by Validation recording-level macro-F1 (the benchmark metric).
Outputs: checkpoint (self-describing), run record, and best-epoch Validation logits at
results/v2/per_sample/<run_id>__validation.npy. The test split is never read here.

Conditions (all off by default; combine freely):
  --specaug          2 freq masks (≤ 20 bins) + 2 time masks (≤ 40 frames), per sample, p=0.8
  --mixup A          mixup with Beta(A, A), soft labels
  --noisemix         add a random other train chunk at −20…−5 dB relative level, label unchanged
  --balanced         class-balanced sampling (p ∝ 1/n_class) instead of shuffling
  --logit-adjust T   logit-adjusted loss (Menon et al. 2021), τ = T
  --crt E            after training, re-train only the classifier head for E epochs, balanced
  --weighting        none | published (w = 1 − n_i/Σn, n = recordings; Faiß et al.) | invsqrt
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from spl.common import DATA, RESULTS, Run, device, git_sha, set_seed
from spl.data.dataset import Bank, Normaliser, Split, species, synthetic_bank
from spl.eval.cls_metrics import summary
from spl.models.classifier import Classifier, save_classifier

K = None   # number of classes, set from species.csv in main()


def class_weights(kind: str, sp: pd.DataFrame, dev) -> torch.Tensor | None:
    if kind == "none":
        return None
    n = torch.as_tensor(sp.sort_index()["n_train_rec"].to_numpy(), dtype=torch.float32)
    w = 1 - n / n.sum() if kind == "published" else n.clamp_min(1).rsqrt()
    return (w / w.mean()).to(dev)


def specaugment(x: torch.Tensor, p: float = 0.8) -> torch.Tensor:
    B, _, Fq, T = x.shape
    dev = x.device
    keep = torch.ones_like(x, dtype=torch.bool)
    apply = (torch.rand(B, device=dev) < p).view(B, 1, 1, 1)
    f_idx = torch.arange(Fq, device=dev).view(1, 1, Fq, 1)
    t_idx = torch.arange(T, device=dev).view(1, 1, 1, T)
    for _ in range(2):
        w = torch.randint(0, 21, (B, 1, 1, 1), device=dev)
        s = (torch.rand(B, 1, 1, 1, device=dev) * (Fq - w)).long()
        keep &= ~((f_idx >= s) & (f_idx < s + w) & apply)
        w = torch.randint(0, 41, (B, 1, 1, 1), device=dev)
        s = (torch.rand(B, 1, 1, 1, device=dev) * (T - w)).long()
        keep &= ~((t_idx >= s) & (t_idx < s + w) & apply)
    return x * keep


@torch.no_grad()
def predict(model, bank, dev, norm, bs=512) -> np.ndarray:
    model.eval()
    out = []
    for x, _, _ in bank.batches(bs, None, dev, norm, drop_last=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x.contiguous(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out).numpy()


def loss_fn(logits, y, w_sample, cw, args, prior_log, y_soft=None):
    if args.logit_adjust:
        logits = logits + args.logit_adjust * prior_log
    if y_soft is not None:
        logp = F.log_softmax(logits.float(), 1)
        per = -(y_soft * (logp * (cw if cw is not None else 1))).sum(1)
    else:
        per = F.cross_entropy(logits.float(), y, weight=cw, reduction="none", label_smoothing=args.label_smoothing)
    return (per * w_sample).sum() / w_sample.sum().clamp_min(1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="effv2s")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--norm", choices=["chunk", "global"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--chunks-per-rec", type=int, default=0, help="cap per epoch (0 = all chunks)")
    ap.add_argument("--eval-every", type=int, default=1, help="validate every N epochs (last always)")
    ap.add_argument("--weighting", choices=["none", "published", "invsqrt"], default="published")
    ap.add_argument("--specaug", action="store_true")
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--noisemix", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--logit-adjust", type=float, default=0.0)
    ap.add_argument("--crt", type=int, default=0)
    ap.add_argument("--syn", nargs="*", default=[])
    ap.add_argument("--syn-weights", nargs="*", default=[], help="per-sample weights .npy (0 = drop)")
    ap.add_argument("--syn-only", action="store_true")
    ap.add_argument("--real-per-class", type=int, default=0, help="CAS matched-n real baseline")
    ap.add_argument("--debug-rows", type=int, default=0, help="smoke test: random N train / N val rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    norm = Normaliser(args.norm)
    sp = species()
    global K
    K = len(sp)
    tiers = sp["tier_v1"]

    banks: list[Bank] = []
    real_rows = None
    if args.real_per_class:
        # matched-n real baseline for CAS: ≤ N chunks per species, spread across recordings
        ti = pd.read_csv(f"{DATA}/train_index.csv", usecols=["row", "class_id", "recording_idx"])
        r = np.random.default_rng(args.seed)
        ti = ti.iloc[r.permutation(len(ti))]
        ti["k"] = ti.groupby("recording_idx").cumcount()          # round-robin over recordings
        ti = ti.sort_values(["class_id", "k"])
        real_rows = ti.groupby("class_id").head(args.real_per_class)["row"].to_numpy()
    if args.debug_rows:
        real_rows = np.sort(np.random.default_rng(0).choice(174_000, args.debug_rows, replace=False))
    real = Split("train", real_rows)
    if not args.syn_only:
        banks.append(real.bank())
    for i, path in enumerate(args.syn):
        w = np.load(args.syn_weights[i]) if i < len(args.syn_weights) else None
        keep = None if w is None else w > 0
        banks.append(synthetic_bank(path, w, keep))           # bank applies `keep` to x, y, w
    train = Bank.concat(banks)
    n_syn = sum(len(b) for b in banks if b.normalised)
    val = Split("validation", np.sort(np.random.default_rng(1).choice(58_000, args.debug_rows, replace=False))
                if args.debug_rows else None)
    vbank = val.bank()

    model = Classifier(args.arch, K, pretrained=not args.no_pretrained).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    cw = class_weights(args.weighting, sp, dev)
    counts = np.bincount(train.y.numpy(), minlength=K).astype(float)
    prior_log = torch.as_tensor(np.log(np.clip(counts, 1, None) / counts.sum()), dtype=torch.float32, device=dev)

    # per-epoch subsampling: ≤ chunks_per_rec random chunks per real recording
    real_rec = real.index["recording_idx"].to_numpy() if not args.syn_only else None
    n_real = len(real.index) if not args.syn_only else 0

    y_all = train.y.numpy()
    p_bal = 1.0 / np.clip(counts[y_all], 1, None)

    def epoch_rows(rng):
        """≤ chunks_per_rec random chunks per real recording (synthetic rows always kept)."""
        if not (args.chunks_per_rec and n_real):
            return None
        r = rng.permutation(n_real)
        rank = pd.Series(r).groupby(real_rec[r]).cumcount().to_numpy()
        return np.concatenate([np.sort(r[rank < args.chunks_per_rec]), np.arange(n_real, len(train))])

    n_epoch_rows = len(train) if not (args.chunks_per_rec and n_real) else len(epoch_rows(np.random.default_rng(0)))
    steps_per_epoch = n_epoch_rows // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch + 1,
                                                pct_start=0.1, anneal_strategy="cos")
    run = Run("cls", {**vars(args), "n_train": len(train), "n_synthetic": n_syn, "git_sha": git_sha()},
              run_id=args.run_name)
    rng = np.random.default_rng(args.seed)
    best, best_logits = -1.0, None
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    def train_epochs(n_epochs, params_opt, sch, head_only=False, balanced_override=False):
        nonlocal best, best_logits
        for ep in range(n_epochs):
            model.train()
            if head_only:
                model.eval(); model.head().train()
            rows = epoch_rows(rng)
            p = p_bal if (args.balanced or balanced_override) else None
            tot, nb = 0.0, 0
            for x, y, w in train.batches(args.batch, rng, dev, norm, sample_p=p, rows=rows):
                if args.noisemix:
                    other = train.gather(rng.integers(0, len(train), len(y)), dev, norm)
                    g = 10 ** (torch.empty(len(y), 1, 1, 1, device=dev).uniform_(-20, -5) / 20)
                    x = (x + g * other) / (1 + g)
                if args.specaug:
                    x = specaugment(x)
                y_soft = None
                if args.mixup > 0:
                    lam = torch.distributions.Beta(args.mixup, args.mixup).sample((len(y),)).to(dev).view(-1, 1, 1, 1)
                    perm = torch.randperm(len(y), device=dev)
                    x = lam * x + (1 - lam) * x[perm]
                    oh = F.one_hot(y, K).float()
                    y_soft = lam.view(-1, 1) * oh + (1 - lam.view(-1, 1)) * oh[perm]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x.contiguous(memory_format=torch.channels_last))
                loss = loss_fn(logits, y, w, cw, args, prior_log, y_soft)
                params_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                params_opt.step()
                if sch is not None:
                    sch.step()
                tot += loss.item(); nb += 1
            if (ep + 1) % args.eval_every and ep + 1 != n_epochs:
                run.epoch(epoch=len(run.rec["history"]) + 1, train_loss=tot / max(nb, 1), head_only=head_only,
                          evaluated=False, rec_macro_f1=-1.0)
                continue
            logits_v = predict(model, vbank, dev, norm)
            s = summary(logits_v, val.index["class_id"].to_numpy(), val.index["recording_idx"].to_numpy(), tiers)
            run.epoch(epoch=len(run.rec["history"]) + 1, train_loss=tot / max(nb, 1), head_only=head_only, **s)
            print(f"[cls] ep {len(run.rec['history'])} loss {tot/max(nb,1):.4f} rec-F1 {s['rec_macro_f1']:.4f} "
                  f"chunk-F1 {s['chunk_macro_f1']:.4f} rec-tiers {s['rec_tier_f1']}", flush=True)
            if s["rec_macro_f1"] > best:
                best, best_logits = s["rec_macro_f1"], logits_v
                save_classifier(args.out, model, args.norm, run.id, git_sha(),
                                {"epoch": len(run.rec["history"]), "val_summary": s, "args": vars(args)})

    train_epochs(args.epochs, opt, sched)
    if args.crt:
        from spl.models.classifier import load_classifier
        m2, _ = load_classifier(args.out, dev)
        model.load_state_dict(m2.state_dict())
        for p_ in model.parameters():
            p_.requires_grad_(False)
        for p_ in model.head().parameters():
            p_.requires_grad_(True)
        opt2 = torch.optim.AdamW(model.head().parameters(), lr=args.lr * 0.1, weight_decay=args.wd)
        # The cRT condition must report a cRT model: reset the selection, otherwise stage 1 would
        # win whenever re-training the head doesn't help and cRT could never score below its base.
        best, best_logits = -1.0, None
        train_epochs(args.crt, opt2, None, head_only=True, balanced_override=True)

    os.makedirs(f"{RESULTS}/per_sample", exist_ok=True)
    np.save(f"{RESULTS}/per_sample/{run.id}__validation.npy", best_logits.astype(np.float16))
    run.finish("completed", best_val_rec_macro_f1=best, checkpoint=args.out)


if __name__ == "__main__":
    main()
