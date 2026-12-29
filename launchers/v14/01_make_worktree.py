"""Build an isolated copy of a6000_worktree with the ProtoTail v8 loss added to the BaCon trainer.
The original folder is only read. Usage:
  python 01_make_worktree.py --src <...>/research_redesign/a6000_worktree --dst <...>/v8e/worktree_v8
v8e: --pe_pull agree, --pe_multi, --pe_head_tau; the D_U head logits (lu0, lu_e) are passed to refresh().
v8f: --pe_space raw (no PLDA in the prototype loss); the default --pe_space plda is exactly v8e.
v8f step 8b: --pe_novel_slots (default 1 = unchanged): K + novel_slots*(C-K) prototypes during training.
v9 (step 9): --pe_start / --pe_ramp (plain BaCon until epoch pe_start, then the prototype loss comes in linearly over pe_ramp epochs),
  --pe_lab (D_L images pulled to their own Known prototype), --pe_pull joint (Known/Novel gate from both branches),
  --pe_on proj (the prototype loss is taken on the projection of the contrastive head instead of the CLS feature).
v10 (step 10): --pe_pull rank (gate of both branches by rank, Known side only), --pe_on both (half of the loss on the CLS feature, half on
  the projection, same teacher).
v11 (step 11): --pe_free M (a Novel image is not pushed away from the M Novel prototypes nearest to its own); train_simgcd_v8.py = the same
  prototype loss, same flags, on the SimGCD trainer (--pe_weight 0 is plain SimGCD).
v12 (step 12): --memax_weight on the SimGCD trainer. It was fixed at 2.0; the authors' scripts use 1, 2 or 4 by data set.
v14 (step 14): --pe_group mng (pseudo groups by mutual neighbours, mng_group.py; the default ward is the old way); --soft_until E on BaCon (its own
  pseudo-label contrastive loss, whose positives come from the classifier head, stops at epoch E, when the prototype loss takes its place).
Without these flags the trainer does exactly what the v8c/v8d/v8f trainer did.
"""
import argparse
import py_compile
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = shutil.ignore_patterns("__pycache__", ".git", "build_kaggle_sowf", "outputs", "dev_outputs", "log", "*.pth", "*.npz", ".venv", "venv")


def sub(s: str, old: str, new: str) -> str:
    assert s.count(old) == 1, f"expected exactly one match, found {s.count(old)}: {old[:80]!r}"
    return s.replace(old, new)


def patch_trainer(s: str) -> str:
    s = s.replace("\r\n", "\n")
    s = sub(s, "from sowf_a6000.eval_suite import eval_locked_3seed\n",
            "from sowf_a6000.eval_suite import eval_locked_3seed\nfrom sowf_a6000.proto_evidence import ProtoEvidence\n")
    s = sub(s, "def main() -> None:\n", '''class _WithItem(torch.utils.data.Dataset):
    """Same merged train set, but the third field is the position in the merged set (D_L first, then D_U)."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, label, _, lab = self.base[i]
        return img, label, int(i), lab


@torch.no_grad()
def _extract_proj(ce_bb, cl_tail_blocks, cl_tail_norm, cl_head, loader, grad_from_block):
    """v9 --pe_on proj: 256-d bottleneck of the contrastive head for a whole split, same order and same eval transform as
    extract_bacon_feats_and_logits (the 65536-d last layer is a fixed-norm linear map and is not needed)."""
    mods = (ce_bb, cl_tail_blocks, cl_tail_norm, cl_head)
    was = [m.training for m in mods]
    for m in mods:
        m.eval()
    out = []
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            fx = forward_frozen_prefix(ce_bb, batch[0].to(DEVICE, non_blocking=True), grad_from_block)
            pr = cl_head.mlp(forward_tail_cls(fx, cl_tail_blocks, cl_tail_norm, ce_bb))
        out.append(F.normalize(pr.float(), dim=-1).cpu().numpy())
    for m, t in zip(mods, was):
        m.train(t)
    return np.concatenate(out, axis=0)


def _order_key(ds):
    """Identity of every item in a dataset, used only to check that two views of D_U share one order."""
    if hasattr(ds, "indices"):
        return [int(i) for i in ds.indices]
    return [int(i) for i in ds.uq_idxs]


def main() -> None:
''')
    s = sub(s, '''    p.add_argument("--out_root", type=str, required=True)\n''', '''    p.add_argument("--pe_weight", type=float, default=0.0, help="ProtoTail v8 prototype-evidence loss weight (0 = off, exact old trainer)")
    p.add_argument("--pe_refresh", type=int, default=10)
    p.add_argument("--pe_dims", type=int, default=128)
    p.add_argument("--pe_tau", type=float, default=0.1)
    p.add_argument("--pe_pull", choices=["all", "novel", "ood", "ood_u", "agree", "joint", "rank"], default="all", help="how Known prototypes attract D_U images: fully, never, by the OOD weight, or by the head's agreement")
    p.add_argument("--pe_multi", action="store_true", default=False, help="v8e: fine sub-prototypes inside each pseudo group")
    p.add_argument("--pe_head_tau", type=float, default=0.1, help="v8e: temperature of the head softmax used by --pe_pull agree (training uses logits/0.1)")
    p.add_argument("--pe_no_calibrate", action="store_true", default=False, help="ablation: keep the over-confident D_L variance")
    p.add_argument("--pe_no_open", action="store_true", default=False, help="ablation: no open slot (no OOD inside)")
    p.add_argument("--pe_space", choices=["plda", "raw"], default="plda", help="v8f: raw = no PLDA (PCA basis, isotropic within-class noise)")
    p.add_argument("--pe_novel_slots", type=float, default=1.0, help="v8f 8b: K + slots*(C-K) prototypes during training (1 = unchanged)")
    p.add_argument("--pe_start", type=int, default=0, help="v9: epochs of plain BaCon before the prototype loss starts (multiple of 10)")
    p.add_argument("--pe_ramp", type=int, default=0, help="v9: epochs over which the prototype loss grows linearly to pe_weight")
    p.add_argument("--pe_lab", type=float, default=0.0, help="v9: weight of the pull of D_L images to their own Known prototype")
    p.add_argument("--pe_free", type=int, default=0, help="v11: nearest Novel prototypes left out of the denominator of a Novel image")
    p.add_argument("--pe_group", choices=["ward", "mng"], default="ward", help="v14: how the pseudo groups are made: k-means + Cap-Ward, or mutual neighbours (needs --pe_novel_slots 1)")
    p.add_argument("--pe_on", choices=["cls", "proj", "both"], default="cls", help="v9: feature the prototype loss is taken on")
    p.add_argument("--soft_until", type=int, default=10**9, help="v14: BaCon's soft pseudo-label contrastive loss is off from this epoch on (default: never off)")
    p.add_argument("--out_root", type=str, required=True)\n''')
    s = sub(s, "            if epoch >= cl_warmup:\n", "            if epoch >= int(args.soft_until):  # v14: the prototype loss does the work of soft_con, the other weights stay\n"
            "                cl_obj = (1.0 - sup_w) * unsup_con + 0.5 * sup_w * sup_con\n            elif epoch >= cl_warmup:\n")
    s = sub(s, '''    pin = DEVICE.type == "cuda"\n    nw_eval''', '''    use_pe = args.pe_weight > 0.0
    if use_pe:
        assert _order_key(train_dataset.unlabelled_dataset) == _order_key(unlabelled_test_ds), "D_U train/eval order differs"
        assert _order_key(train_dataset.labelled_dataset) == _order_key(labelled_test_ds), "D_L train/eval order differs"
        assert args.pe_start % 10 == 0 and 0 <= args.pe_start < args.epochs or args.epochs < 10, "--pe_start must be a multiple of 10 below --epochs"
    pin = DEVICE.type == "cuda"\n    nw_eval''')
    s = sub(s, "    train_loader = DataLoader(\n        train_dataset, num_workers", "    train_loader = DataLoader(\n        _WithItem(train_dataset) if use_pe else train_dataset, num_workers")
    s = sub(s, "    seed_everything(args.seed + 1000)\n", '''    pe, pe2, pe_rows = None, None, []
    if use_pe:
        pe = ProtoEvidence(K, C, dims=args.pe_dims, tau=args.pe_tau, calibrate=not args.pe_no_calibrate,
                           open_slot=not args.pe_no_open, pull=args.pe_pull, multi=args.pe_multi, head_tau=args.pe_head_tau,
                           space=args.pe_space, novel_slots=args.pe_novel_slots, lab_w=args.pe_lab, free=args.pe_free, group=args.pe_group, device=DEVICE)

        def pe_refresh(xl_, yl_, xu_, lu_, ep_):
            nonlocal pe2
            kw = {}
            if args.pe_on in ("proj", "both"):
                kw = {"x_lab_loss": _extract_proj(ce_bb, cl_tail_blocks, cl_tail_norm, cl_head, lab_eval_loader, args.grad_from_block),
                      "x_du_loss": _extract_proj(ce_bb, cl_tail_blocks, cl_tail_norm, cl_head, du_eval_loader, args.grad_from_block)}
            st_ = pe.refresh(xl_, yl_, xu_, seed=args.seed, logits_du=lu_, **(kw if args.pe_on == "proj" else {}))
            if args.pe_on == "both":
                pe2 = pe.with_centres(kw["x_lab_loss"], kw["x_du_loss"], yl_)
            pe_rows.append({"epoch": ep_, **st_})
            return st_

        if args.pe_start == 0:
            st_pe = pe_refresh(xl0, yl0, xu0, lu0, 0)
            print(f"[PROTO-EVIDENCE ep0] w={args.pe_weight} {st_pe}", flush=True)
        else:
            print(f"[PROTO-EVIDENCE] plain BaCon until epoch {args.pe_start}, ramp {args.pe_ramp}, w={args.pe_weight}, on={args.pe_on}, lab={args.pe_lab}, free={args.pe_free}, pull={args.pe_pull}, slots={args.pe_novel_slots}, group={args.pe_group}", flush=True)

    seed_everything(args.seed + 1000)\n''')
    s = sub(s, '''        ce_bb.train(); ce_head.train(); cl_tail_blocks.train(); cl_head.train(); cl_tail_norm.eval()\n''', '''            if use_pe and (epoch == args.pe_start or (args.pe_refresh > 0 and epoch > args.pe_start and epoch % args.pe_refresh == 0)):
                st_pe = pe_refresh(xl_e, yl_e, xu_e, lu_e, epoch)
                print(f"[PROTO-EVIDENCE refresh ep{epoch}] {st_pe}", flush=True)

        m_pe = 0.0
        pe_on_now = use_pe and epoch >= args.pe_start
        pe_w = float(args.pe_weight) * (min(1.0, (epoch - args.pe_start + 1) / args.pe_ramp) if args.pe_ramp > 0 else 1.0)
        ce_bb.train(); ce_head.train(); cl_tail_blocks.train(); cl_head.train(); cl_tail_norm.eval()\n''')
    s = sub(s, "        if epoch > 0 and epoch % 10 == 0:\n            xl_e",
            "        if epoch > 0 and (epoch % 10 == 0 or (use_pe and epoch == args.pe_start)):  # pe_start is a multiple of 10 except in smoke runs\n            xl_e")
    s = sub(s, "                    x_du=xu_f.astype(np.float16), y_du=yu_f,\n", "                    x_du=xu_f.astype(np.float16), y_du=yu_f, logits_du=lu_f.astype(np.float16),\n")
    s = sub(s, "            images, class_labels, _, mask_lab = batch\n", "            images, class_labels, item_idx, mask_lab = batch\n")
    s = sub(s, "            cl_val = float(cl_obj.item())\n", '''            if pe_on_now:
                pe_in, pe_item = cl_cls, item_idx.to(DEVICE, non_blocking=True).long()
                if args.pe_on in ("proj", "both"):
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                        pe_in = cl_head.mlp(cl_cls)
                if args.pe_on == "both":
                    pe_loss = 0.5 * pe.loss(cl_cls, pe_item, mask_lab, class_labels) + 0.5 * pe2.loss(pe_in, pe_item, mask_lab, class_labels)
                else:
                    pe_loss = pe.loss(pe_in, pe_item, mask_lab, class_labels)
                cl_total = cl_total + pe_w * pe_loss
                m_pe += float(pe_loss.item())
            cl_val = float(cl_obj.item())\n''')
    s = sub(s, "cl={m_cl/n_st:.3f} srd={m_srd/n_st:.3f}) \"", "cl={m_cl/n_st:.3f} srd={m_srd/n_st:.3f} pe={m_pe/n_st:.3f}) \"")
    s = sub(s, '''                    "bia_lambda": args.bia_lambda,\n''', '''                    "bia_lambda": args.bia_lambda,
                    "proto_evidence": {"weight": args.pe_weight, "refresh": args.pe_refresh, "dims": args.pe_dims, "tau": args.pe_tau, "pull": args.pe_pull, "multi": args.pe_multi, "head_tau": args.pe_head_tau, "space": args.pe_space, "novel_slots": args.pe_novel_slots, "start": args.pe_start, "ramp": args.pe_ramp, "lab": args.pe_lab, "on": args.pe_on, "free": args.pe_free, "group": args.pe_group, "soft_until": args.soft_until,
                                       "calibrate": not args.pe_no_calibrate, "open_slot": not args.pe_no_open, "log": pe_rows},\n''')
    return s


def patch_simgcd(s: str, flags: str) -> str:
    """The same prototype loss on SimGCD (one backbone, one head). flags = the --pe_* argument lines of the BaCon trainer."""
    s = s.replace("\r\n", "\n")
    s = sub(s, "from sowf_a6000.eval_suite import eval_locked_3seed\n",
            "from sowf_a6000.eval_suite import eval_locked_3seed\nfrom sowf_a6000.proto_evidence import ProtoEvidence\n")
    s = sub(s, "def main() -> None:\n", '''class _WithItem(torch.utils.data.Dataset):
    """Same merged train set, but the third field is the position in the merged set (D_L first, then D_U)."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, label, _, lab = self.base[i]
        return img, label, int(i), lab


def _order_key(ds):
    """Identity of every item in a dataset, used only to check that two views of D_U share one order."""
    if hasattr(ds, "indices"):
        return [int(i) for i in ds.indices]
    return [int(i) for i in ds.uq_idxs]


def main() -> None:
''')
    s = sub(s, '''    p.add_argument("--out_root", type=str, required=True)\n''', '''    p.add_argument("--memax_weight", type=float, default=2.0, help="v12: weight of the mean-entropy term; the authors' scripts: 1, CUB 2, CIFAR-100 4")\n''' + flags)
    s = sub(s, "clu_loss = clu_loss + 2.0 * me_max", "clu_loss = clu_loss + float(args.memax_weight) * me_max")
    s = sub(s, '''    pin = DEVICE.type == "cuda"\n    nw_eval''', '''    use_pe = args.pe_weight > 0.0
    if use_pe:
        assert _order_key(train_dataset.unlabelled_dataset) == _order_key(unlabelled_test_ds), "D_U train/eval order differs"
        assert _order_key(train_dataset.labelled_dataset) == _order_key(labelled_test_ds), "D_L train/eval order differs"
        assert args.pe_on == "cls" and args.val_frac == 0.0 and args.pe_start >= 1, "SimGCD host: --pe_on cls, no holdout, --pe_start >= 1"
    pin = DEVICE.type == "cuda"\n    nw_eval''')
    s = sub(s, "        train_dataset, num_workers=args.num_workers", "        _WithItem(train_dataset) if use_pe else train_dataset, num_workers=args.num_workers")
    s = sub(s, "    seed_everything(args.seed + 1000)\n", '''    pe, pe_rows = None, []
    if use_pe:
        pe = ProtoEvidence(K, C, dims=args.pe_dims, tau=args.pe_tau, calibrate=not args.pe_no_calibrate,
                           open_slot=not args.pe_no_open, pull=args.pe_pull, multi=args.pe_multi, head_tau=args.pe_head_tau,
                           space=args.pe_space, novel_slots=args.pe_novel_slots, lab_w=args.pe_lab, free=args.pe_free, group=args.pe_group, device=DEVICE)
        print(f"[PROTO-EVIDENCE] plain SimGCD until epoch {args.pe_start}, ramp {args.pe_ramp}, w={args.pe_weight}, on={args.pe_on}, lab={args.pe_lab}, free={args.pe_free}, pull={args.pe_pull}, slots={args.pe_novel_slots}, group={args.pe_group}", flush=True)

    seed_everything(args.seed + 1000)\n''')
    s = sub(s, "        student.train()\n", '''        pe_on_now = use_pe and epoch >= args.pe_start
        if pe_on_now and (epoch == args.pe_start or (args.pe_refresh > 0 and epoch % args.pe_refresh == 0)):
            xl_p, _, yl_p = extract_features_and_logits(backbone, projector, lab_eval_loader)
            xu_p, lu_p, _ = extract_features_and_logits(backbone, projector, du_eval_loader)
            st_pe = pe.refresh(xl_p, yl_p, xu_p, seed=args.seed, logits_du=lu_p)
            pe_rows.append({"epoch": epoch, **st_pe})
            print(f"[PROTO-EVIDENCE refresh ep{epoch}] {st_pe}", flush=True)
        m_pe = 0.0
        pe_w = float(args.pe_weight) * (min(1.0, (epoch - args.pe_start + 1) / args.pe_ramp) if args.pe_ramp > 0 else 1.0)
        student.train()\n''')
    s = sub(s, "            images, class_labels, _, mask_lab = batch\n", "            images, class_labels, item_idx, mask_lab = batch\n")
    s = sub(s, "            optimizer.zero_grad(set_to_none=True)\n", '''            if pe_on_now:
                pe_loss = pe.loss(s_cls, item_idx.to(DEVICE, non_blocking=True).long(), mask_lab, class_labels)
                loss = loss + pe_w * pe_loss
                m_pe += float(pe_loss.item())
            optimizer.zero_grad(set_to_none=True)\n''')
    s = sub(s, "clu={m_clu/n_st:.3f} srd={m_srd/n_st:.3f}) \"", "clu={m_clu/n_st:.3f} srd={m_srd/n_st:.3f} pe={m_pe/n_st:.3f}) \"")
    s = sub(s, "                    x_du=xu_f.astype(np.float16), y_du=yu_f,\n", "                    x_du=xu_f.astype(np.float16), y_du=yu_f, logits_du=lu_f.astype(np.float16),\n")
    s = sub(s, '''                    "val_frac": args.val_frac, "srd_weight": args.srd_weight,''', '''                    "host": "simgcd", "memax_weight": args.memax_weight, "proto_evidence": {"weight": args.pe_weight, "pull": args.pe_pull, "multi": args.pe_multi, "space": args.pe_space, "novel_slots": args.pe_novel_slots, "start": args.pe_start,
                                                           "ramp": args.pe_ramp, "lab": args.pe_lab, "free": args.pe_free, "group": args.pe_group, "log": pe_rows},
                    "val_frac": args.val_frac, "srd_weight": args.srd_weight,''')
    return s


def patch_resume(s: str, host: str) -> str:
    """Step 13: --stop_epoch N ends the run after epoch N with stop_features.npz, partial.json and ckpt.pt; --resume ckpt.pt goes on from there.
    Step 14: --ckpt_every N writes last.pt after every N epochs, and the same command started again goes on from last.pt (Modal takes machines away).
    Without these flags nothing changes."""
    s = sub(s, "from sowf_a6000.proto_evidence import ProtoEvidence\n", "from sowf_a6000.proto_evidence import ProtoEvidence\nfrom sowf_a6000.resume_ckpt import find_last, load_banks, load_state, save_last, save_state\n")
    s = sub(s, '''    p.add_argument("--out_root", type=str, required=True)\n''', '''    p.add_argument("--stop_epoch", type=int, default=0, help="step 13: stop after this epoch and save a checkpoint (0 = off)")
    p.add_argument("--resume", type=str, default="", help="step 13: ckpt.pt written by --stop_epoch")
    p.add_argument("--ckpt_every", type=int, default=0, help="step 14: write last.pt after every N epochs and go on from it when the same command is started again (0 = off)")
    p.add_argument("--out_root", type=str, required=True)\n''')
    s = sub(s, "    if args.epochs not in eval_milestones:\n", '''    if args.stop_epoch or args.resume or args.ckpt_every:
        assert args.srd_weight == 0.0, "stop and resume were written for runs without the relation loss"
        assert args.stop_epoch % 10 == 0 or args.epochs < 10, "--stop_epoch must be a multiple of 10 (a refresh epoch)"
    if 0 < args.stop_epoch < args.epochs and args.stop_epoch not in eval_milestones:
        eval_milestones = sorted(eval_milestones + [args.stop_epoch])
    if args.epochs not in eval_milestones:\n''')
    if host == "bacon":
        mods, steps = '{"ce_bb": ce_bb, "ce_head": ce_head, "cl_tail": cl_tail_blocks, "cl_norm": cl_tail_norm, "cl_head": cl_head}', '{"opt_ce": optimizer_ce, "opt_cl": optimizer_cl, "sch_ce": scheduler_ce, "sch_cl": scheduler_cl, "scaler": scaler}'
        take = 'est_freqs, logit_adj = extra["est_freqs"].to(DEVICE), extra["logit_adj"].to(DEVICE)'
        banks, bank_list = 'pe2 = load_banks(pe, extra["banks"], DEVICE)', "[pe, pe2]"
        give = ', "est_freqs": est_freqs.detach().cpu(), "logit_adj": logit_adj.detach().cpu()'
    else:
        mods, steps, take, give = '{"backbone": backbone, "projector": projector}', '{"opt": optimizer, "sch": scheduler, "scaler": scaler}', "pass", ""
        banks, bank_list = 'load_banks(pe, extra["banks"], DEVICE)', "[pe]"
    s = sub(s, "    for epoch in range(args.epochs):\n        t_ep = time.time()\n", f'''    first_epoch, force_ep = 0, 0
    ck_mods, ck_steps = {mods}, {steps}
    if args.ckpt_every and not args.resume:
        args.resume = find_last(out_dir)
    if args.resume:
        first_epoch, extra = load_state(args.resume, args, ck_mods, ck_steps)
        if "banks" in extra:  # last.pt: the prototype bank is in the file, so nothing is refreshed out of turn
            {banks}
        else:
            force_ep = first_epoch
        milestone_rows, pe_rows[:] = extra["milestone_rows"], extra["pe_rows"]
        t0 -= extra["train_sec"]
        {take}

    for epoch in range(first_epoch, args.epochs):
        t_ep = time.time()\n''')
    if host == "bacon":
        s = sub(s, "        if epoch > 0 and (epoch % 10 == 0 or (use_pe and epoch == args.pe_start)):", "        if epoch > 0 and (epoch % 10 == 0 or (use_pe and epoch == args.pe_start) or epoch == force_ep):")
        s = sub(s, "            if use_pe and (epoch == args.pe_start or (args.pe_refresh > 0 and epoch > args.pe_start and epoch % args.pe_refresh == 0)):",
                "            if use_pe and (epoch == args.pe_start or (epoch > args.pe_start and (epoch == force_ep or (args.pe_refresh > 0 and epoch % args.pe_refresh == 0)))):")
    else:
        s = sub(s, "        if pe_on_now and (epoch == args.pe_start or (args.pe_refresh > 0 and epoch % args.pe_refresh == 0)):",
                "        if pe_on_now and (epoch in (args.pe_start, force_ep) or (args.pe_refresh > 0 and epoch % args.pe_refresh == 0)):")
    end = '                print(f"[DONE] {args.run_name} saved to {out_dir} in {time.time()-t0:.1f}s", flush=True)\n'
    s = sub(s, end, end + f'''
        if args.stop_epoch == ep1 and ep1 < args.epochs:
            same = np.array_equal(yt_f, yu_f) and xt_f.shape == xu_f.shape  # Herbarium 19: Test is D_U
            np.savez_compressed(out_dir / "stop_features.npz", x_lab=xl_f, y_lab=yl_f, x_du=xu_f, y_du=yu_f, logits_du=lu_f, num_known=np.int64(K), num_classes=np.int64(C),
                                **({{}} if same else dict(x_test=xt_f, y_test=yt_f, logits_test=lt_f)))
            save_state(out_dir / "ckpt.pt", args, ep1, ck_mods, ck_steps, {{"milestone_rows": milestone_rows, "pe_rows": pe_rows, "train_sec": time.time() - t0{give}}})
            (out_dir / "partial.json").write_text(json.dumps({{"run_name": args.run_name, "stopped_at": ep1, "epochs": args.epochs, "train_sec": round(time.time() - t0, 1),
                                                              "milestones": milestone_rows, "proto_log": pe_rows}}, indent=2), encoding="utf-8")
            print(f"[STOPPED FOR THE CHECK] {{args.run_name}} after epoch {{ep1}} of {{args.epochs}}, {{time.time()-t0:.0f}}s", flush=True)
            return
        if args.ckpt_every and ep1 % args.ckpt_every == 0 and ep1 < args.epochs:
            save_last(out_dir, args, ep1, ck_mods, ck_steps, {{"milestone_rows": milestone_rows, "pe_rows": pe_rows, "train_sec": time.time() - t0{give}}}, {bank_list})
''')
    return s


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--src", required=True)
    a.add_argument("--dst", required=True)
    a = a.parse_args()
    src, dst = Path(a.src).resolve(), Path(a.dst).resolve()
    assert (src / "sowf_a6000" / "train_bacon_killtest.py").is_file(), f"trainer not found under {src}"
    assert src != dst and src not in dst.parents, "dst must be outside src"
    if dst.exists():
        assert (dst / "V8_COPY.txt").is_file(), f"{dst} exists and was not made by this script; choose another --dst"
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=SKIP)
    (dst / "V8_COPY.txt").write_text("made by 01_make_worktree.py\n", encoding="utf-8")
    shutil.copy2(HERE / "proto_evidence.py", dst / "sowf_a6000" / "proto_evidence.py")
    shutil.copy2(HERE / "resume_ckpt.py", dst / "sowf_a6000" / "resume_ckpt.py")
    shutil.copy2(HERE / "mng_group.py", dst / "sowf_a6000" / "mng_group.py")
    s = (src / "sowf_a6000" / "train_bacon_killtest.py").read_text(encoding="utf-8")
    out = dst / "sowf_a6000" / "train_bacon_v8.py"
    out.write_text(patch_resume(patch_trainer(s), "bacon"), encoding="utf-8", newline="\n")
    bacon = out.read_text(encoding="utf-8")
    flags = "".join(x + "\n" for x in bacon.split("\n") if x.startswith('    p.add_argument("--pe_') or x == '    p.add_argument("--out_root", type=str, required=True)')
    sim = dst / "sowf_a6000" / "train_simgcd_v8.py"
    sim.write_text(patch_resume(patch_simgcd((src / "sowf_a6000" / "train_simgcd_killtest.py").read_text(encoding="utf-8"), flags), "simgcd"), encoding="utf-8", newline="\n")
    for f in (out, sim, dst / "sowf_a6000" / "proto_evidence.py", dst / "sowf_a6000" / "mng_group.py"):
        py_compile.compile(str(f), doraise=True)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
