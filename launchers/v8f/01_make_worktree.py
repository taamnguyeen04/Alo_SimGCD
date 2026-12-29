"""Build an isolated copy of a6000_worktree with the ProtoTail v8 loss added to the BaCon trainer.
The original folder is only read. Usage:
  python 01_make_worktree.py --src <...>/research_redesign/a6000_worktree --dst <...>/v8e/worktree_v8
v8e: --pe_pull agree, --pe_multi, --pe_head_tau; the D_U head logits (lu0, lu_e) are passed to refresh().
v8f: --pe_space raw (no PLDA in the prototype loss); the default --pe_space plda is exactly v8e.
v8f step 8b: --pe_novel_slots (default 1 = unchanged): K + novel_slots*(C-K) prototypes during training.
Without these flags the trainer does exactly what the v8c/v8d trainer did.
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
    p.add_argument("--pe_pull", choices=["all", "novel", "ood", "ood_u", "agree"], default="all", help="how Known prototypes attract D_U images: fully, never, by the OOD weight, or by the head's agreement")
    p.add_argument("--pe_multi", action="store_true", default=False, help="v8e: fine sub-prototypes inside each pseudo group")
    p.add_argument("--pe_head_tau", type=float, default=0.1, help="v8e: temperature of the head softmax used by --pe_pull agree (training uses logits/0.1)")
    p.add_argument("--pe_no_calibrate", action="store_true", default=False, help="ablation: keep the over-confident D_L variance")
    p.add_argument("--pe_no_open", action="store_true", default=False, help="ablation: no open slot (no OOD inside)")
    p.add_argument("--pe_space", choices=["plda", "raw"], default="plda", help="v8f: raw = no PLDA (PCA basis, isotropic within-class noise)")
    p.add_argument("--pe_novel_slots", type=float, default=1.0, help="v8f 8b: K + slots*(C-K) prototypes during training (1 = unchanged)")
    p.add_argument("--out_root", type=str, required=True)\n''')
    s = sub(s, '''    pin = DEVICE.type == "cuda"\n    nw_eval''', '''    use_pe = args.pe_weight > 0.0
    if use_pe:
        assert _order_key(train_dataset.unlabelled_dataset) == _order_key(unlabelled_test_ds), "D_U train/eval order differs"
        assert _order_key(train_dataset.labelled_dataset) == _order_key(labelled_test_ds), "D_L train/eval order differs"
    pin = DEVICE.type == "cuda"\n    nw_eval''')
    s = sub(s, "    train_loader = DataLoader(\n        train_dataset, num_workers", "    train_loader = DataLoader(\n        _WithItem(train_dataset) if use_pe else train_dataset, num_workers")
    s = sub(s, "    seed_everything(args.seed + 1000)\n", '''    pe, pe_rows = None, []
    if use_pe:
        pe = ProtoEvidence(K, C, dims=args.pe_dims, tau=args.pe_tau, calibrate=not args.pe_no_calibrate,
                           open_slot=not args.pe_no_open, pull=args.pe_pull, multi=args.pe_multi, head_tau=args.pe_head_tau,
                           space=args.pe_space, novel_slots=args.pe_novel_slots, device=DEVICE)
        st_pe = pe.refresh(xl0, yl0, xu0, seed=args.seed, logits_du=lu0)
        pe_rows.append({"epoch": 0, **st_pe})
        print(f"[PROTO-EVIDENCE ep0] w={args.pe_weight} {st_pe}", flush=True)

    seed_everything(args.seed + 1000)\n''')
    s = sub(s, '''        ce_bb.train(); ce_head.train(); cl_tail_blocks.train(); cl_head.train(); cl_tail_norm.eval()\n''', '''            if use_pe and args.pe_refresh > 0 and epoch % args.pe_refresh == 0:
                st_pe = pe.refresh(xl_e, yl_e, xu_e, seed=args.seed, logits_du=lu_e)
                pe_rows.append({"epoch": epoch, **st_pe})
                print(f"[PROTO-EVIDENCE refresh ep{epoch}] {st_pe}", flush=True)

        m_pe = 0.0
        ce_bb.train(); ce_head.train(); cl_tail_blocks.train(); cl_head.train(); cl_tail_norm.eval()\n''')
    s = sub(s, "            images, class_labels, _, mask_lab = batch\n", "            images, class_labels, item_idx, mask_lab = batch\n")
    s = sub(s, "            cl_val = float(cl_obj.item())\n", '''            if use_pe:
                pe_loss = pe.loss(cl_cls, item_idx.to(DEVICE, non_blocking=True).long(), mask_lab, class_labels)
                cl_total = cl_total + float(args.pe_weight) * pe_loss
                m_pe += float(pe_loss.item())
            cl_val = float(cl_obj.item())\n''')
    s = sub(s, "cl={m_cl/n_st:.3f} srd={m_srd/n_st:.3f}) \"", "cl={m_cl/n_st:.3f} srd={m_srd/n_st:.3f} pe={m_pe/n_st:.3f}) \"")
    s = sub(s, '''                    "bia_lambda": args.bia_lambda,\n''', '''                    "bia_lambda": args.bia_lambda,
                    "proto_evidence": {"weight": args.pe_weight, "refresh": args.pe_refresh, "dims": args.pe_dims, "tau": args.pe_tau, "pull": args.pe_pull, "multi": args.pe_multi, "head_tau": args.pe_head_tau, "space": args.pe_space, "novel_slots": args.pe_novel_slots,
                                       "calibrate": not args.pe_no_calibrate, "open_slot": not args.pe_no_open, "log": pe_rows},\n''')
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
    s = (src / "sowf_a6000" / "train_bacon_killtest.py").read_text(encoding="utf-8")
    out = dst / "sowf_a6000" / "train_bacon_v8.py"
    out.write_text(patch_trainer(s), encoding="utf-8", newline="\n")
    for f in (out, dst / "sowf_a6000" / "proto_evidence.py"):
        py_compile.compile(str(f), doraise=True)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
