"""Modal L4 launcher for ProtoTail v8b/v8c/v8d/v8e. Same image, volume and data layout as sowf_a6000/modal_bacon_v2.py.
Put this file next to worktree_v8. NOTHING here may be started before Tam says yes to the GPU step.
v8e (step 7), one Modal account per pack, never above 30 USD spent per account:
  modal run modal_v8.py::check                                  (what the volume of this account holds; CPU, cents)
  modal run modal_v8.py::prep                                   (only if check says Aircraft or DINOv2 is missing)
  modal run          modal_v8.py::launch --pack r7_smoke          (1 epoch: CUB agree+multi, Cars agree; waits)
  modal run          modal_v8.py::launch --pack r7_smoke_air      (1 epoch: Aircraft ood and agree; for accounts 2 and 3, checks image and data)
  modal run --detach modal_v8.py::launch --pack r7_main           (account 1: agree, oodm, agreem x Air/Cars/CUB x seeds 0-2 = 27 runs)
  modal run --detach modal_v8.py::launch --pack r7_seeds          (account 2: base, ood, agree, oodm, agreem x Air/Cars x seeds 3-4 = 20 runs)
  modal run --detach modal_v8.py::launch --pack r7_backup         (account 3: ood without calibration / without open slot, all at weight 0.3 = 15 runs)
  Pack kaggle_c100 (15 runs) is for Kaggle through kaggle_v8.py, not Modal.
v13 (step 13): packs kaggle_v13_*, v13_smoke*: ImageNet-100-LT and Herbarium 19 (Kaggle, kaggle_v13.py)
v14 (step 14): packs kaggle_v14, v14_smoke: the prototype loss with the groups of mng_group.py, and a slower backbone (Kaggle, kaggle_v14.py)
v11 (step 11): packs kaggle_v11, kaggle_v11_c100, kaggle_v11_sim, kaggle_v11_confirm (Kaggle, kaggle_v11.py), v11_smoke (Modal, 2 runs of 2 epochs)
v10 (step 10): packs kaggle_v10 and kaggle_v10_c100 (Kaggle, kaggle_v10.py), v10_smoke (Modal, 2 runs of 2 epochs):
  modal run          modal_v8.py::launch --pack v10_smoke
v9 (step 9): packs kaggle_v9 (Kaggle, kaggle_v9.py), v9_smoke and v9_start (Modal):
  modal run          modal_v8.py::launch --pack v9_smoke          (2 runs of 2 epochs, waits)
  modal run --detach modal_v8.py::launch --pack v9_start          (4 runs of 100 epochs)
v8f (step 8): ProtoTail WITHOUT SW-GCD = BaCon host with --srd_weight 0 (no relation loss, no SOWF buffer), plus the prototype loss.
  Packs kaggle_nosw (36 runs) and kaggle_nosw_smoke (3 runs of 1 epoch) are for Kaggle through kaggle_v8f.py, not Modal.
  Step 8b: arms *_ns2 add --pe_novel_slots 2 (K + 2(C-K) prototypes during training), the fix for starved Novel classes.
  modal run          modal_v8.py::launch --pack smoke          (1 epoch, waits for the end)
  modal run --detach modal_v8.py::launch --pack pilot --pull ood   (3 runs of 100 epochs)
  modal run          modal_v8.py::launch --pack smoke_u           (v8c: 1 epoch on Aircraft with pull ood_u)
  modal run --detach modal_v8.py::launch --pack pilot_u           (v8c: Aircraft, pull ood_u, 3 seeds)
  modal run          modal_v8.py::launch --pack smoke2           (1 epoch on CUB and Cars, checks the data)
  modal run --detach modal_v8.py::launch --pack round4           (CUB and Cars: SW-GCD and v8b ood, 3 seeds each; Aircraft pull all, 3 seeds)
  modal volume get bacon-storage outputs/v8_modal ./runs_v8       (download)
Packs not to start yet: c100, ablate.
"""
import os
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE_REPO, STORE = "/root/simgcd", "/bacon-storage"
DATA, OUT_ROOT, HUB = f"{STORE}/data", f"{STORE}/outputs/v8_modal", f"{STORE}/torch-cache"

app = modal.App("prototail-v8-l4")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(str(HERE / "worktree_v8"), remote_path=REMOTE_REPO,
                   ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"])
)
volume = modal.Volume.from_name("bacon-storage", create_if_missing=False)

# SW-GCD settings per dataset are those of modal_bacon_v2.py: bacon_v2_air/cars_*_swgcd_a0 and bacon_v2_cub_*_swgcd_t0d.
# minutes = time limit of one run; the run is stopped after it (cost cap).
AIR = dict(dataset="aircraft", imb_ratio=10, srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=10, anchor_alpha=0.0, minutes=72)
CARS = dict(AIR, dataset="scars", minutes=80)
CUB = dict(dataset="cub", imb_ratio=10, srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=0, anchor_alpha=1.0, minutes=58)
C100 = dict(dataset="cifar100", imb_ratio=50, srd_weight=2.0, sowf_mode="wiener", sowf_refresh=0, anchor_alpha=1.0)
# v8e arms. "base" = SW-GCD (no prototype loss). Older packs keep using the arm name as the pull mode.
ARMS = {
    "base": None,
    "ood": dict(pull="ood"),
    "agree": dict(pull="agree"),
    "oodm": dict(pull="ood", multi=True),
    "agreem": dict(pull="agree", multi=True),
    "ood_nocal": dict(pull="ood", extra=["--pe_no_calibrate"]),
    "ood_noopen": dict(pull="ood", extra=["--pe_no_open"]),
    "all_w03": dict(pull="all", weight=0.3),
    # v8f: the same prototype arms with NO PLDA anywhere in the prototype loss (--pe_space raw)
    "oodm_raw": dict(pull="ood", multi=True, extra=["--pe_space", "raw"]),
    "ood_raw": dict(pull="ood", extra=["--pe_space", "raw"]),
    "all_raw": dict(pull="all", extra=["--pe_space", "raw"]),
    # v8f step 8b: Novel slots x2 during training (the Pseudo branch keeps K + 2(C-K) prototypes; scorers still use C groups)
    "oodm_raw_ns2": dict(pull="ood", multi=True, extra=["--pe_space", "raw", "--pe_novel_slots", "2"]),
    "allm_raw_ns2": dict(pull="all", multi=True, extra=["--pe_space", "raw", "--pe_novel_slots", "2"]),
}


def _v9(start, ramp, pull="ood", lab=0.0, on="cls", slots="2", free=0):
    """v9 (step 9): oodm_raw_ns2 of step 8 that starts after `start` epochs of plain BaCon. No PLDA, no SW-GCD."""
    return dict(pull=pull, multi=True, extra=["--pe_space", "raw", "--pe_novel_slots", slots, "--pe_start", str(start), "--pe_ramp", str(ramp)]
                + (["--pe_lab", str(lab)] if lab else []) + (["--pe_on", on] if on != "cls" else []) + (["--pe_free", str(free)] if free else []) + ["--dump_milestone_npz"])


ARMS.update({
    "w30": _v9(30, 10),                                        # step-8 loss, only later
    "w30l": _v9(30, 10, lab=0.35),                             # + D_L images held at their own Known prototype
    "w30lj": _v9(30, 10, pull="joint", lab=0.35),              # + Known/Novel gate made by both branches  <- main arm of rule R9
    "w30ljp": _v9(30, 10, pull="joint", lab=0.35, on="proj"),  # the same, loss taken behind the projection head
    "w10lj": _v9(10, 10, pull="joint", lab=0.35),              # start epoch 10 and 50 instead of 30 (Modal, sensitivity)
    "w50lj": _v9(50, 10, pull="joint", lab=0.35),
    "w1lj": _v9(1, 1, pull="joint", lab=0.35),                 # smoke only: 2 epochs, starts at epoch 1
    "w1ljp": _v9(1, 1, pull="joint", lab=0.35, on="proj"),
    # v10 (step 10): both start from w30l, the best arm of step 9
    "w30lr": _v9(30, 10, pull="rank", lab=0.35),               # gate of both branches by rank, Known side only
    "w30lb": _v9(30, 10, lab=0.35, on="both"),                 # half of the loss on the CLS feature, half on the projection
    "w1lr": _v9(1, 1, pull="rank", lab=0.35),                  # smoke only
    "w1lb": _v9(1, 1, lab=0.35, on="both"),
    # v11 (step 11): one change from w30l each
    "w30lf": _v9(30, 10, lab=0.35, free=5),                    # Novel images are not pushed from the 5 nearest Novel prototypes
    "w30l15": _v9(30, 10, lab=0.15),                           # weaker D_L anchor (the agent's proposal 2b)
    "w30ls1": _v9(30, 10, lab=0.35, slots="1"),                # C prototypes instead of K + 2(C-K)
    "w30la": _v9(30, 10, pull="all", lab=0.35),                # ablation: no OOD gate
    "w30lf15": _v9(30, 10, lab=0.15, free=5),                 # free and lab15 together
    "w30lw3": dict(_v9(30, 10, lab=0.35), weight=0.3),         # half of the whole prototype loss (0.3 instead of 0.6)
    "w1lf": _v9(1, 1, lab=0.35, free=5),                       # smoke only
    "w1l": _v9(1, 1, lab=0.35),
    # v12 (step 12): ablation only, one centre per prototype instead of fine sub-prototypes
    "w30lnm": dict(_v9(30, 10, lab=0.35), multi=False),
    "w1lnm": dict(_v9(1, 1, lab=0.35), multi=False),
})
# tighter time limits for step 7 (about 1.3 x the usual time on Modal L4), so a stuck run cannot eat the credit
R7 = {"air": dict(AIR, minutes=65), "cars": dict(CARS, minutes=72), "cub": dict(CUB, minutes=48)}
NEW = ("agree", "oodm", "agreem")
# v8f: same settings as R7 but SW-GCD off. srd_weight 0 makes the trainer skip the relation loss and the SOWF buffer
# (use_srd is False), so the other --sowf_* / --anchor_alpha / --adaptive_srd flags are ignored.
NOSW = {t: dict(d, srd_weight=0.0) for t, d in R7.items()}
# step-8 arm name -> prototype arm of ARMS ("base" = no prototype loss, i.e. plain BaCon here). The advisor keeps PLDA and SW-GCD
# for another paper: pt_oodm_raw = ProtoTail with no SW-GCD and no PLDA; pt_oodm_raw_ns2 = the same + Novel slots x2 (the fix for
# Novel errors); pt_allm_raw_ns2 = Novel slots x2 without the OOD gate (open slot kept). (Step 8 first had pt_oodm with PLDA and
# pt_all_raw here; PLDA is reserved, so they were replaced before any run.)
R8_ARMS = {"bacon": "base", "pt_oodm_raw": "oodm_raw", "pt_oodm_raw_ns2": "oodm_raw_ns2", "pt_allm_raw_ns2": "allm_raw_ns2"}
R11_ARMS = {"pt11_free": "w30lf", "pt11_lab15": "w30l15", "pt11_ns1": "w30ls1", "pt11_nogate": "w30la",
            "pt11_freelab": "w30lf15", "pt11_w03": "w30lw3"}
# memax_weight of SimGCD in the authors' scripts (github.com/CVMI-Lab/SimGCD, scripts/run_*.sh). Steps 11 and before had 2 everywhere, right only for CUB.
MEMAX = {"air": 1, "cars": 1, "cub": 2, "c100": 4, "in100": 1, "herb": 1}
SIM_ARMS = {"simgcd": "base", "simgcd_pt": "w30l"}  # second host, same settings as on BaCon
R10_ARMS = {"pt10_rank": "w30lr", "pt10_both": "w30lb"}
C100N = dict(C100, srd_weight=0.0, minutes=300)  # BaCon host on CIFAR-100-LT (80 Known, IR 50); minutes = estimate that fits a T4 kernel
R9_ARMS = {"pt9_w30": "w30", "pt9_w30l": "w30l", "pt9_w30lj": "w30lj", "pt9_w30ljp": "w30ljp"}
# v13 (step 13): the two sets that published LT-GCD papers use. Both are long-tailed as they are, so there is no --imb_ratio.
#   ImageNet-100-LT: BaCon's own list files, 50 Known + 50 Novel, IR 213, 100 epochs, exactly the locked settings.
#   Herbarium 19: 341 Known + 342 Novel species, natural long tail, 50 epochs, because 100 epochs do not fit into one Kaggle session. The prototype loss
#   then starts at epoch 20 and its ramp is 5 epochs; every other setting is the locked one. Fixed before the runs. Its Test is D_U (no usable validation folder).
IN100 = dict(dataset="imagenet_100", imb_ratio=None, srd_weight=0.0, sowf_mode="wiener", sowf_refresh=0, anchor_alpha=1.0, minutes=165)
HERB = dict(dataset="herbarium_19", imb_ratio=None, srd_weight=0.0, sowf_mode="wiener", sowf_refresh=0, anchor_alpha=1.0, epochs=50, eval_epochs="20,30,50", minutes=235)
ARMS["w20l5"] = _v9(20, 5, lab=0.35)
ARMS["w20l5f"] = _v9(20, 5, lab=0.35, free=5)
V13_SET = {"in100": dict(IN100, eval_epochs="30,40,50,60,100"), "herb": dict(HERB, eval_epochs="20,25,30,50")}  # more scores before the check, to be seen in the live log
SIMH = {"host": "simgcd", "memax": 1}  # the authors' value for ImageNet-100 and Herbarium
# step 13. "w30l" = the locked model (pt9_w30l). "free" = pt11_free (a Novel image is not pushed from the 5 nearest Novel prototypes), only if Tam asks for it
V13 = {"pt11_free": ({"in100": "w30lf", "herb": "w20l5f"}, {}), "simgcd_free": ({"in100": "w30lf", "herb": "w20l5f"}, SIMH),
       "pt9_w30l": ({"in100": "w30l", "herb": "w20l5"}, {}), "simgcd_pt": ({"in100": "w30l", "herb": "w20l5"}, SIMH)}
# v14 (step 14): the loss of pt9_w30l with ONE change, the groups (--pe_group mng: exactly C groups, the number of prototypes follows the size of a group).
#   pt14   starts where pt9_w30l starts (epoch 30 of 100; Herbarium epoch 20 of 50)
#   e      ("early") starts at epoch 0. Only for ImageNet-100-LT and CIFAR-100-LT, where the frozen DINOv2 features already give good groups
#   r      ("replace") from the epoch the loss starts, BaCon's own pseudo-label contrastive loss is off: its positives come from the classifier head and are
#          wrong for 72% (Novel) and 92% (small Novel classes) of their weight on ImageNet-100-LT, against 37% and 54% in the new groups
#   s      ("slow") learning rate of the backbone x 0.1, heads unchanged. "slow" alone is plain BaCon with that change
def _v14(start, ramp, replace=False):
    return dict(pull="ood", multi=True, extra=["--pe_space", "raw", "--pe_group", "mng", "--pe_novel_slots", "1", "--pe_start", str(start), "--pe_ramp", str(ramp),
                                               "--pe_lab", "0.35", "--dump_milestone_npz"] + (["--soft_until", str(start)] if replace else []))


ARMS.update({"m30": _v14(30, 10), "m0": _v14(0, 10), "m20l5": _v14(20, 5), "m1r": _v14(1, 1, True), "m0s": _v14(0, 1), "m0sr": _v14(0, 1, True),  # m1r, m0s, m0sr: smoke only
             "m30r": _v14(30, 10, True), "m0r": _v14(0, 10, True), "m20l5r": _v14(20, 5, True)})
SLOW = ["--bb_lr_scale", "0.1"]
V14 = {"pt14e": ("m0", []), "pt14er": ("m0r", []), "slow": ("base", SLOW), "pt14es": ("m0", SLOW), "pt14ers": ("m0r", SLOW)}  # ImageNet-100-LT, CIFAR-100-LT
# CIFAR-100-LT of step 14 has imbalance 100 (set name c100ir100), the value in the papers of BaCon and LTL; the runs of steps 10 to 12 (set name c100) have 50.
C100H = dict(C100N, imb_ratio=100, minutes=165)
V14_REST = {"pt14": "", "pt14r": "r"}  # Herbarium, Aircraft, Cars, CUB
V14_SET = {"in100": dict(IN100, eval_epochs="30,60,100"), "c100ir100": dict(C100H, eval_epochs="30,60,100")}
PACKS = {
    "smoke": [dict(AIR, run_name="v8_smoke_air_s0_1ep", seed=0, epochs=1, eval_epochs="1")],
    "pilot": [dict(AIR, run_name=f"v8_air_s{s}_100ep_pe06", seed=s) for s in (0, 1, 2)],
    "smoke_u": [dict(AIR, run_name="v8c_smoke_air_s0_1ep_oodu", seed=0, epochs=1, eval_epochs="1", arm="ood_u", minutes=15)],
    "pilot_u": [dict(AIR, run_name=f"v8c_air_s{s}_100ep_oodu", seed=s, arm="ood_u", minutes=60) for s in (0, 1, 2)],
    # Colab or any GPU machine, through run_jobs.py (Modal is not used for these)
    "colab_smoke": [dict(CUB, run_name="v8b_smoke_cub_s0_1ep_all", seed=0, epochs=1, eval_epochs="1", arm="all", minutes=30),
                    dict(CARS, run_name="v8b_smoke_cars_s0_1ep_all", seed=0, epochs=1, eval_epochs="1", arm="all", minutes=40)],
    "colab_all": [dict(CARS, run_name="v8b_cars_s0_100ep_base_colab", seed=0, arm="base")]
                 + [dict(CARS, run_name=f"v8b_cars_s{s}_100ep_all", seed=s, arm="all") for s in (0, 1, 2)]
                 + [dict(CUB, run_name="v8b_cub_s0_100ep_base_colab", seed=0, arm="base")]
                 + [dict(CUB, run_name=f"v8b_cub_s{s}_100ep_all", seed=s, arm="all") for s in (0, 1, 2)],
    "colab_base_rest": [dict(d, run_name=f"v8b_{t}_s{s}_100ep_base_colab", seed=s, arm="base") for t, d in (("cars", CARS), ("cub", CUB)) for s in (1, 2)],
    "smoke2": [dict(CUB, run_name="v8b_smoke_cub_s0_1ep_ood", seed=0, epochs=1, eval_epochs="1", arm="ood", minutes=20),
               dict(CARS, run_name="v8b_smoke_cars_s0_1ep_ood", seed=0, epochs=1, eval_epochs="1", arm="ood", minutes=25)],
    "round4": [dict(d, run_name=f"v8b_{t}_s{s}_100ep_{a}", seed=s, arm=a) for t, d in (("cars", CARS), ("cub", CUB)) for a in ("base", "ood") for s in (0, 1, 2)]
              + [dict(AIR, run_name=f"v8_air_s{s}_100ep_pe06_all", seed=s, arm="all") for s in (0, 1, 2)],
    "c100": [dict(C100, run_name=f"v8_c100_ir50_s{s}_100ep_pe06", seed=s) for s in (1, 2)],
    "ablate": [dict(AIR, run_name=f"v8_air_s{s}_100ep_pe06_{t}", seed=s, extra=[f]) for s in (0, 1, 2)
               for t, f in (("nocal", "--pe_no_calibrate"), ("noopen", "--pe_no_open"))],
    # ---- v8e, step 7 ----
    "r7_smoke": [dict(R7["cub"], run_name="v8e_smoke_cub_s0_1ep_agreem", seed=0, epochs=1, eval_epochs="1", arm="agreem", minutes=25),
                 dict(R7["cars"], run_name="v8e_smoke_cars_s0_1ep_agree", seed=0, epochs=1, eval_epochs="1", arm="agree", minutes=30)],
    "r7_smoke_air": [dict(R7["air"], run_name=f"v8e_smoke_air_s0_1ep_{a}", seed=0, epochs=1, eval_epochs="1", arm=a, minutes=20) for a in ("ood", "agree")],
    # longest runs first, so the last wave is made of short CUB runs
    "r7_main": [dict(R7[t], run_name=f"v8e_{t}_s{s}_100ep_{a}", seed=s, arm=a) for t in ("cars", "air", "cub") for s in (0, 1, 2) for a in NEW],
    "r7_seeds": [dict(R7[t], run_name=f"v8e_{t}_s{s}_100ep_{a}", seed=s, arm=a) for t in ("cars", "air") for s in (3, 4) for a in ("base", "ood") + NEW],
    "r7_backup": [dict(R7[t], run_name=f"v8e_{t}_s{s}_100ep_{a}", seed=s, arm=a) for t in ("air", "cub") for s in (0, 1, 2) for a in ("ood_nocal", "ood_noopen")]
                 + [dict(R7["cub"], run_name=f"v8e_cub_s{s}_100ep_all_w03", seed=s, arm="all_w03") for s in (0, 1, 2)],
    # Kaggle T4 (kaggle_v8.py + run_jobs.py), base and every arm on the same platform; minutes = limit on a T4
    "kaggle_c100": [dict(C100, run_name=f"v8e_c100_s{s}_100ep_{a}", seed=s, arm=a, minutes=640) for s in (0, 1, 2) for a in ("base", "ood") + NEW],
    # ---- v8f, step 8: ProtoTail without SW-GCD, Kaggle T4 x2 (kaggle_v8f.py + run_jobs.py); minutes = Modal limits, run_jobs --slow scales them ----
    # order = seed, then set (longest first), then arm: run_jobs keeps this order, so the arms of one set run side by side on the two GPUs
    "kaggle_nosw": [dict(NOSW[t], run_name=f"v8f_{t}_s{s}_100ep_{a}", seed=s, arm=R8_ARMS[a]) for s in (0, 1, 2) for t in ("cars", "air", "cub") for a in R8_ARMS],
    "kaggle_nosw_smoke": [dict(NOSW["cars"], run_name="v8f_smoke_cars_s0_1ep_bacon", seed=0, epochs=1, eval_epochs="1", arm="base", minutes=30),
                          dict(NOSW["air"], run_name="v8f_smoke_air_s0_1ep_pt_oodm_raw", seed=0, epochs=1, eval_epochs="1", arm="oodm_raw", minutes=30),
                          dict(NOSW["cub"], run_name="v8f_smoke_cub_s0_1ep_pt_oodm_raw_ns2", seed=0, epochs=1, eval_epochs="1", arm="oodm_raw_ns2", minutes=25)],
    # ---- v9, step 9: the prototype loss starts after 30 epochs of plain BaCon. Kaggle T4 x2 through kaggle_v9.py; baselines = the bacon runs of step 8 ----
    "kaggle_v9": [dict(NOSW[t], run_name=f"v9_{t}_s{s}_100ep_{a}", seed=s, arm=R9_ARMS[a]) for a in R9_ARMS for s in (0, 1, 2) for t in ("cars", "air", "cub")],
    # Modal L4: 2-epoch smoke of the new code, then the start epoch 10 / 50 on Aircraft and CUB (baselines: bacon_v2_air_s0 / cub_s0 ..._plain, also L4)
    "v9_smoke": [dict(NOSW["cub"], run_name="v9_smoke_cub_s0_2ep_w1lj", seed=0, epochs=2, eval_epochs="1,2", arm="w1lj", minutes=20),
                 dict(NOSW["air"], run_name="v9_smoke_air_s0_2ep_w1ljp", seed=0, epochs=2, eval_epochs="1,2", arm="w1ljp", minutes=20)],
    # ---- v11, step 11 ----
    "kaggle_v11": [dict(NOSW[t], run_name=f"v11_{t}_s{s}_100ep_{a}", seed=s, arm=m) for a, m in R11_ARMS.items() for s in (0, 1, 2) for t in ("cars", "air", "cub")],
    "kaggle_v11_c100": [dict(C100N, run_name=f"v11_c100_s{s}_100ep_{a}", seed=s, arm=m) for a, m in R11_ARMS.items() for s in (0, 1, 2)],
    "kaggle_v11_sim": [dict(NOSW[t], run_name=f"v11_{t}_s{s}_100ep_{a}", seed=s, arm=m, host="simgcd") for a, m in SIM_ARMS.items() for s in (0, 1, 2) for t in ("cars", "air", "cub")],
    "kaggle_v11_confirm": [dict(NOSW[t], run_name=f"v11_{t}_s{s}_100ep_{a}", seed=s, arm=m) for a, m in R11_ARMS.items() for s in (3, 4) for t in ("cars", "air", "cub")],
    # ---- v12, step 12: tables of the paper. The locked model is not changed. SelEx = baseline only, with its authors' own settings ----
    "kaggle_v12_simc100": [dict(C100N, memax=MEMAX["c100"], run_name=f"v12_c100_s{s}_100ep_{a}", seed=s, arm=m, host="simgcd") for a, m in SIM_ARMS.items() for s in (0, 1, 2)],
    "kaggle_v12_sim": [dict(NOSW[t], memax=MEMAX[t], run_name=f"v12_{t}_s{s}_100ep_{a}", seed=s, arm=m, host="simgcd") for a, m in SIM_ARMS.items() for s in (3, 4) for t in ("cars", "air", "cub")]
                      + [dict(NOSW[t], memax=MEMAX[t], run_name=f"v12_{t}_s{s}_100ep_{a}", seed=s, arm=m, host="simgcd") for a, m in SIM_ARMS.items() for s in (0, 1, 2) for t in ("cars", "air")],
    "kaggle_v12_selex": [dict(NOSW[t], run_name=f"v12_{t}_s{s}_50ep_selex", seed=s, arm="base", host="selex", epochs=50, eval_epochs="25,50", minutes=90) for s in (0, 1, 2) for t in ("cars", "air", "cub")]
                        + [dict(C100N, run_name=f"v12_c100_s{s}_20ep_selex", seed=s, arm="base", host="selex", epochs=20, eval_epochs="10,20", minutes=150) for s in (0, 1, 2)],
    "kaggle_v12_nomulti": [dict(NOSW[t], run_name=f"v12_{t}_s{s}_100ep_pt12_nomulti", seed=s, arm="w30lnm") for s in (0, 1, 2) for t in ("cars", "air", "cub")],
    "v12_smoke": [dict(C100N, memax=MEMAX["c100"], run_name="v12_smoke_c100_s0_2ep_simgcd_w1l", seed=0, epochs=2, eval_epochs="2", arm="w1l", host="simgcd", minutes=40),
                  dict(NOSW["cars"], run_name="v12_smoke_cars_s0_2ep_selex", seed=0, epochs=2, eval_epochs="2", arm="base", host="selex", minutes=30),
                  dict(C100N, run_name="v12_smoke_c100_s0_1ep_selex", seed=0, epochs=1, eval_epochs="1", arm="base", host="selex", minutes=40),
                  dict(NOSW["air"], run_name="v12_smoke_air_s0_2ep_w1lnm", seed=0, epochs=2, eval_epochs="2", arm="w1lnm", minutes=30)],
    # ---- v13, step 13: baselines run in one piece, our runs stop at the check epoch ("stop") and go on from their checkpoint after the check ----
    "kaggle_v13_base": [dict(V13_SET[t], run_name=f"v13_{t}_s{s}_{100 if t == 'in100' else 50}ep_{h}", seed=s, arm="base", **({"host": "simgcd", "memax": 1} if h == "simgcd" else {}))
                        for t in ("in100", "herb") for h in ("bacon", "simgcd") for s in (0, 1, 2)],
    "kaggle_v13_ours": [dict(V13_SET[t], run_name=f"v13_{t}_s{s}_{100 if t == 'in100' else 50}ep_{a}", seed=s, arm=m[t], stop=60 if t == "in100" else 30, **h)
                        for a, (m, h) in V13.items() for t in ("in100", "herb") for s in (0, 1, 2)],
    "kaggle_v13_selex": [dict(IN100, run_name=f"v13_in100_s{s}_20ep_selex", seed=s, arm="base", host="selex", epochs=20, eval_epochs="10,20", minutes=110) for s in (0, 1, 2)]
                        + [dict(HERB, run_name=f"v13_herb_s{s}_50ep_selex", seed=s, arm="base", host="selex", minutes=330) for s in (0, 1, 2)],
    # BaCon exactly as in the authors' run_imagenet100.sh and bacon.py: 200 epochs, batch 256, alpha 0, no averaging of the estimated class sizes.
    # (Their paper says alpha 0.8, appendix C.3; our BaCon runs use 0.8.) A baseline only, no prototype loss.
    "kaggle_v13_orig": [dict(IN100, run_name=f"v13_in100_s{s}_200ep_bacon_orig", seed=s, arm="base", epochs=200, eval_epochs="100,200", batch=256, alpha_known="0", freq_ema="0", minutes=330)
                        for s in (0, 1, 2)],
    "v13_smoke": [dict(HERB, run_name="v13_smoke_herb_s0_2ep_w1l", seed=0, epochs=2, eval_epochs="1,2", arm="w1l", minutes=60, stop=1),
                  dict(IN100, run_name="v13_smoke_in100_s0_2ep_simgcd_w1l", seed=0, epochs=2, eval_epochs="1,2", arm="w1l", host="simgcd", memax=1, minutes=40, stop=1)],
    "v13_smoke_selex": [dict(IN100, run_name="v13_smoke_in100_s0_2ep_selex", seed=0, epochs=2, eval_epochs="2", arm="base", host="selex", minutes=40),
                        dict(HERB, run_name="v13_smoke_herb_s0_2ep_selex", seed=0, epochs=2, eval_epochs="2", arm="base", host="selex", minutes=70)],
    "v11_smoke": [dict(NOSW["air"], run_name="v11_smoke_air_s0_2ep_w1lf", seed=0, epochs=2, eval_epochs="1,2", arm="w1lf", minutes=20),
                  dict(NOSW["cub"], run_name="v11_smoke_cub_s0_2ep_simgcd_w1l", seed=0, epochs=2, eval_epochs="1,2", arm="w1l", host="simgcd", minutes=20)],
    # ---- v14, step 14: does training with the new groups help? Baselines = the plain BaCon runs of steps 8, 10 and 13, same seeds ----
    "kaggle_v14": [dict(V14_SET[t], run_name=f"v14_{t}_s{s}_100ep_{a}", seed=s, arm=m, extra=list(x)) for t in ("in100", "c100ir100") for a, (m, x) in V14.items() for s in (0, 1, 2)]
                  + [dict(V14_SET["c100ir100"], run_name=f"v14_c100ir100_s{s}_100ep_bacon", seed=s, arm="base") for s in (0, 1, 2)]
                  + [dict(HERB, eval_epochs="20,30,50", run_name=f"v14_herb_s{s}_50ep_{a}", seed=s, arm="m20l5" + r) for a, r in V14_REST.items() for s in (0, 1, 2)]
                  + [dict(NOSW[t], run_name=f"v14_{t}_s{s}_100ep_{a}", seed=s, arm="m30" + r) for a, r in V14_REST.items() for s in (0, 1, 2) for t in ("cars", "air", "cub")],
    # the other two hosts, plain: SimGCD (authors' memax weight; simgcdslow = backbone learning rate x 0.1) and SelEx (authors' settings, 20 epochs as in step 12)
    "kaggle_v14_base": [dict(C100H, minutes=140, memax=MEMAX["c100"], run_name=f"v14_c100ir100_s{s}_100ep_{a}", seed=s, arm="base", host="simgcd", extra=list(x)) for a, x in (("simgcd", []), ("simgcdslow", SLOW)) for s in (0, 1, 2)]
                       + [dict(IN100, minutes=130, memax=MEMAX["in100"], run_name=f"v14_in100_s{s}_100ep_simgcdslow", seed=s, arm="base", host="simgcd", extra=list(SLOW)) for s in (0, 1, 2)]
                       + [dict(C100H, run_name=f"v14_c100ir100_s{s}_20ep_selex", seed=s, arm="base", host="selex", epochs=20, eval_epochs="10,20", minutes=140) for s in (0, 1, 2)],
    "v14_smoke": [dict(IN100, run_name="v14_smoke_in100_s0_2ep_m0sr", seed=0, epochs=2, eval_epochs="1,2", arm="m0sr", minutes=40),
                  dict(C100H, run_name="v14_smoke_c100ir100_s0_2ep_m0s_slow", seed=0, epochs=2, eval_epochs="1,2", arm="m0s", minutes=40, extra=list(SLOW)),
                  dict(C100H, run_name="v14_smoke_c100ir100_s0_2ep_dino1", seed=0, epochs=2, eval_epochs="1,2", arm="base", minutes=40, extra=["--backbone", "dino_vitb16"]),
                  dict(NOSW["cub"], run_name="v14_smoke_cub_s0_2ep_m1r", seed=0, epochs=2, eval_epochs="1,2", arm="m1r", minutes=20)],
    # Herbarium 19 as long as the authors of SimGCD train (200 epochs instead of our 50), plain hosts, only on Modal (modal_v14.py, with checkpoints): asked on 2026-12-25,
    # because plain SimGCD gives 51.9 (image average) after 50 epochs and the published number with DINOv2 is 58.7. minutes: 0.82 of it is the estimate for an L4.
    "v14_long": [dict(HERB, epochs=200, eval_epochs="50,100,200", minutes=m, run_name=f"v14_herb_s{s}_200ep_{h}", seed=s, arm="base", **x)
                 for h, m, x in (("simgcd", 700, SIMH), ("bacon", 780, {})) for s in (0, 1, 2)]
                + [dict(HERB, epochs=2, eval_epochs="2", minutes=40, run_name="v14_smoke_herb_s0_2ep_simgcd", seed=0, arm="base", **SIMH)],
    # last round (request yeu_cau_agent_buoc15.md, 2026-12-26). Plain hosts only, no prototype loss.
    # slow / simgcdslow on the other sets: does the rule "slower backbone only where frozen features are already good on the labelled images" hold?
    # dino1: BaCon with DINO ViT-B/16, the backbone of the published tables of BaCon and LTL
    "kaggle_v14_last": [dict(NOSW[t], memax=MEMAX[t], run_name=f"v14_{t}_s{s}_100ep_{a}", seed=s, arm="base", extra=list(SLOW), **h)
                        for s in (0, 1, 2) for t in ("cars", "air", "cub") for a, h in (("slow", {}), ("simgcdslow", {"host": "simgcd"}))]
                       + [dict(HERB, memax=MEMAX["herb"], run_name=f"v14_herb_s{s}_50ep_{a}", seed=s, arm="base", extra=list(SLOW), **h)
                          for s in (0, 1, 2) for a, h in (("slow", {}), ("simgcdslow", {"host": "simgcd"}))]
                       + [dict(C100H, minutes=140, memax=MEMAX["c100"], run_name="v14_c100ir100_s2_100ep_simgcdslow", seed=2, arm="base", host="simgcd", extra=list(SLOW)),
                          dict(IN100, minutes=130, memax=MEMAX["in100"], run_name="v14_in100_s2_100ep_simgcdslow", seed=2, arm="base", host="simgcd", extra=list(SLOW))]
                       + [dict(V14_SET[t], run_name=f"v14_{t}_s{s}_100ep_dino1", seed=s, arm="base", extra=["--backbone", "dino_vitb16"]) for s in (0, 1, 2) for t in ("in100", "c100ir100")],
    # BaCon as its authors run it (their run_imagenet100.sh, run_cifar100.sh and the defaults of model/bacon.py): DINO ViT-B/16, 200 epochs, batch 256, alpha 0,
    # no averaging of the estimated class sizes. One seed, to see where the gap to the published numbers comes from (request yeu_cau_agent_bacon_goc.md, 2026-12-26).
    # A look every 10 epochs: their code reports the epoch with the best Test accuracy, we report the last one; epoch_curve.csv shows the difference. Only a diagnosis.
    "v14_orig": [dict(V14_SET[t], run_name=f"v14_{t}_s0_200ep_dino1_orig", seed=0, arm="base", epochs=200, eval_epochs=",".join(map(str, range(10, 201, 10))), batch=256,
                      alpha_known="0", freq_ema="0", minutes=m, extra=["--backbone", "dino_vitb16"]) for t, m in (("in100", 365), ("c100ir100", 290))],
    # ---- v10, step 10 ----
    "kaggle_v10": [dict(NOSW[t], run_name=f"v10_{t}_s{s}_100ep_{a}", seed=s, arm=R10_ARMS[a]) for a in R10_ARMS for s in (0, 1, 2) for t in ("cars", "air", "cub")],
    "kaggle_v10_c100": [dict(C100N, run_name=f"v10_c100_s{s}_100ep_{a}", seed=s, arm=m) for s in (0, 1, 2) for a, m in (("bacon", "base"), ("pt9_w30l", "w30l"), ("pt10_rank", "w30lr"), ("pt10_both", "w30lb"))],
    "kaggle_v10_confirm": [dict(NOSW[t], run_name=f"v10_{t}_s{s}_100ep_{a}", seed=s, arm=m) for a, m in (("bacon", "base"), ("pt9_w30l", "w30l"), ("pt10_rank", "w30lr"), ("pt10_both", "w30lb"))
                           for s in (3, 4) for t in ("cars", "air", "cub")],  # seeds that played no part in choosing the arm
    "v10_smoke": [dict(NOSW["air"], run_name="v10_smoke_air_s0_2ep_w1lr", seed=0, epochs=2, eval_epochs="1,2", arm="w1lr", minutes=20),
                  dict(NOSW["cub"], run_name="v10_smoke_cub_s0_2ep_w1lb", seed=0, epochs=2, eval_epochs="1,2", arm="w1lb", minutes=20)],
    "v9_start": [dict(NOSW[t], run_name=f"v9_{t}_s0_100ep_pt9_{a}", seed=0, arm=a) for t in ("air", "cub") for a in ("w10lj", "w50lj")],
}


def pe_args(j):
    """Prototype-loss flags of one job. None = SW-GCD base."""
    a = ARMS.get(j["arm"], dict(pull=j["arm"])) if j["arm"] != "base" else None
    if a is None:
        return []
    return (["--pe_weight", str(a.get("weight", 0.6)), "--pe_refresh", "10", "--pe_dims", "128", "--pe_tau", "0.1", "--pe_pull", a["pull"]]
            + (["--pe_multi"] if a.get("multi") else []) + a.get("extra", []))


def imb(j):
    return [] if j["imb_ratio"] is None else ["--imb_ratio", str(j["imb_ratio"])]


def command_simgcd(j):
    """SimGCD host (v11): the trainer's own defaults, same epochs, batch and evaluation as the BaCon host; relation loss off.
    v12: memax = the authors' --memax_weight for the set (jobs without it are the old runs, with 2)."""
    assert float(j["srd_weight"]) == 0.0
    return ["python", "-u", "sowf_a6000/train_simgcd_v8.py", "--run_name", j["run_name"], "--dataset", j["dataset"], *imb(j),
            "--seed", str(j["seed"]), "--epochs", str(j.get("epochs", 100)), "--batch_size", "128", "--num_workers", "4", "--srd_weight", "0.0",
            "--eval_epochs", j.get("eval_epochs", "30,60,100"), "--out_root", OUT_ROOT] + (["--memax_weight", str(j["memax"])] if "memax" in j else []) + pe_args(j) + j.get("extra", [])


def command_selex(j):
    """SelEx baseline (v12): the authors' settings per dataset (--official_selex: blocks, temperature, smoothing, weight decay), 50 epochs on the
    fine-grained sets and 20 on CIFAR-100, relation loss off. No prototype loss here."""
    assert float(j["srd_weight"]) == 0.0 and j["arm"] == "base"
    return ["python", "-u", "sowf_a6000/train_selex_killtest.py", "--run_name", j["run_name"], "--dataset", j["dataset"], *imb(j),
            "--seed", str(j["seed"]), "--official_selex", "--epochs", str(j["epochs"]), "--batch_size", "128", "--num_workers", "4", "--srd_weight", "0.0",
            "--eval_epochs", j["eval_epochs"], "--out_root", OUT_ROOT]


def command(j):
    if j.get("host") == "simgcd":
        return command_simgcd(j)
    if j.get("host") == "selex":
        return command_selex(j)
    return ["python", "-u", "sowf_a6000/train_bacon_v8.py", "--run_name", j["run_name"], "--dataset", j["dataset"], *imb(j),
            "--seed", str(j["seed"]), "--epochs", str(j.get("epochs", 100)), "--batch_size", str(j.get("batch", 128)), "--num_workers", "4",
            "--dist_power", "1.1", "--memax_weight", "1.0", "--cl_warmup", "1", "--known_sampling_power", j.get("alpha_known", "0.8"), "--novel_sampling_power", "0.5",
            "--freq_mode", "kmeans", "--freq_ema", j.get("freq_ema", "0.5"), "--srd_weight", str(j["srd_weight"]), "--sowf_mode", j["sowf_mode"], "--sowf_beta", "0.20",
            "--sowf_refresh", str(j["sowf_refresh"]), "--anchor_alpha", str(j["anchor_alpha"]), "--srd_tau_s", "0.15", "--srd_tau_t", "0.10",
            "--adaptive_srd", "--bia_lambda", "0.0", "--eval_epochs", j.get("eval_epochs", "30,60,100"), "--out_root", OUT_ROOT] + pe_args(j) + j.get("extra", [])


def env_line():
    """Versions and GPU, written at the top of every run.log, so runs on different accounts or machines can be compared."""
    import sys
    code = ("import importlib\nv = {}\nfor m in ('torch', 'torchvision', 'numpy', 'scipy', 'sklearn'):\n    try:\n        v[m] = importlib.import_module(m).__version__\n"
            "    except Exception:\n        v[m] = '?'\ntry:\n    import torch\n    v['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'\n"
            "except Exception:\n    v['gpu'] = '?'\nprint('[ENV] ' + ' '.join(f'{k}={x}' for k, x in v.items()))")
    try:  # v9: in a clean process, because the stand-in for the modal package breaks `import torch` in run_jobs.py (step 8 logged gpu=?)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        line = [x for x in r.stdout.splitlines() if x.startswith("[ENV]")]
        return (line[-1] if line else "[ENV] gpu=? " + r.stderr.strip()[-200:].replace("\n", " ")) + "\n"
    except Exception as e:
        return f"[ENV] gpu=? {type(e).__name__}\n"


def data_env():
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TORCH_HOME=HUB)
    repo, w = f"{HUB}/hub/facebookresearch_dinov2_main", f"{HUB}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    assert os.path.isfile(f"{repo}/hubconf.py") and os.path.isfile(w), "DINOv2 cache is not on this volume: wrong Modal account?"
    env["SIMGCD_DINO_REPO"], env["SIMGCD_DINO_WEIGHTS"] = repo, w
    a = f"{DATA}/aircraft/fgvc-aircraft-2013b"
    env["SIMGCD_AIRCRAFT_ROOT"] = a if os.path.isdir(f"{a}/data/images") else f"{DATA}/aircraft"
    env["SIMGCD_CIFAR100_ROOT"] = f"{DATA}/cifar100"
    env["SIMGCD_CUB_ROOT"] = f"{DATA}/cub" if os.path.isdir(f"{DATA}/cub/CUB_200_2011") else DATA
    env["SIMGCD_SCARS_ROOT"] = f"{DATA}/cars"
    env["SIMGCD_IMAGENET_ROOT"], env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA}/imagenet", f"{DATA}/herbarium"  # v13
    return env


@app.function(image=image, gpu="L4", volumes={STORE: volume}, cpu=4.0, memory=16384, timeout=85 * 60, retries=0, max_containers=9)  # each run also stops itself after j["minutes"]
def run_job(j):
    volume.reload()
    d = Path(OUT_ROOT) / j["run_name"]
    if (d / "summary.json").is_file():
        return f"SKIP {j['run_name']}: already done"
    env = data_env()
    if j["dataset"] == "aircraft":
        assert os.path.isdir(env["SIMGCD_AIRCRAFT_ROOT"] + "/data/images"), "Aircraft images are not on this volume: wrong Modal account?"
    if j["dataset"] == "cub":
        assert os.path.isfile(env["SIMGCD_CUB_ROOT"] + "/CUB_200_2011/images.txt"), "CUB is not on this volume"
    if j["dataset"] == "scars":
        assert os.path.isdir(env["SIMGCD_SCARS_ROOT"]) and os.listdir(env["SIMGCD_SCARS_ROOT"]), "Stanford Cars is not on this volume"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "run.log", "w", encoding="utf-8") as lf:
        lf.write(env_line())
        p = subprocess.Popen(command(j), cwd=REMOTE_REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        t0, limit = time.time(), 60 * j.get("minutes", 72)
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            if time.time() - t0 > limit:
                p.kill()
                lf.write(f"[STOPPED] time limit of {limit // 60} min reached\n")
                break
            if "[MILESTONE" in line:
                lf.flush()
                volume.commit()
        rc = p.wait()
    volume.commit()
    if rc:
        raise RuntimeError(f"{j['run_name']} failed with code {rc}")
    return f"DONE {j['run_name']}"


@app.function(image=image, volumes={STORE: volume}, cpu=2.0, memory=4096, timeout=10 * 60)
def check_volume():
    """CPU only: lists what this account's volume holds for step 7."""
    a = f"{DATA}/aircraft/fgvc-aircraft-2013b/data/images"
    items = {
        "aircraft": os.path.isdir(a) or os.path.isdir(f"{DATA}/aircraft/data/images"),
        "cub": os.path.isfile(f"{DATA}/cub/CUB_200_2011/images.txt") or os.path.isfile(f"{DATA}/CUB_200_2011/images.txt"),
        "cars": os.path.isdir(f"{DATA}/cars") and bool(os.listdir(f"{DATA}/cars")),
        "dinov2_repo": os.path.isfile(f"{HUB}/hub/facebookresearch_dinov2_main/hubconf.py"),
        "dinov2_weights": os.path.isfile(f"{HUB}/hub/checkpoints/dinov2_vitb14_pretrain.pth"),
        "v8_outputs": sorted(os.listdir(OUT_ROOT))[:200] if os.path.isdir(OUT_ROOT) else [],
    }
    return items


@app.function(image=image, volumes={STORE: volume}, cpu=4.0, memory=8192, timeout=60 * 60)
def prep_volume():
    """CPU only, needs internet: downloads FGVC-Aircraft (torchvision) and DINOv2 ViT-B/14 (torch.hub) into the volume if missing.
    CUB and Stanford Cars cannot be downloaded here: upload them with `modal volume put` (see the request file)."""
    import torch
    import torchvision
    done = []
    if not os.path.isdir(f"{DATA}/aircraft/fgvc-aircraft-2013b/data/images"):
        torchvision.datasets.FGVCAircraft(root=f"{DATA}/aircraft", split="trainval", download=True)
        done.append("aircraft")
    if not os.path.isfile(f"{HUB}/hub/checkpoints/dinov2_vitb14_pretrain.pth"):
        os.environ["TORCH_HOME"] = HUB
        torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)
        done.append("dinov2")
    volume.commit()
    return done or ["nothing to do"]


@app.local_entrypoint()
def check():
    for k, v in check_volume.remote().items():
        print(f"{k}: {v}")


@app.local_entrypoint()
def prep():
    print("prepared:", prep_volume.remote())


@app.local_entrypoint()
def launch(pack: str = "smoke", pull: str = "ood"):
    assert pull in ("all", "novel", "ood", "ood_u")
    jobs = [j if "arm" in j else dict(j, run_name=f"{j['run_name']}_{pull}", arm=pull) for j in PACKS[pack]]
    print(f"[PACK] {pack}: {len(jobs)} runs", flush=True)
    if "smoke" in pack:
        for j in jobs:
            print(run_job.remote(j))
        return
    for j in jobs:
        print("[SPAWNED]", j["run_name"], run_job.spawn(j).object_id, flush=True)
