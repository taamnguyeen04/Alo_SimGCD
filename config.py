# -----------------
# DATASET ROOTS (every root can be overridden by an env var; the Kaggle runner
# kaggle_run_simgcd.py sets them after locating the data under /kaggle/input)
# -----------------
import os as _os
cifar_10_root = _os.environ.get('SIMGCD_CIFAR10_ROOT', '${DATASET_DIR}/cifar10')
cifar_100_root = _os.environ.get('SIMGCD_CIFAR100_ROOT', '${DATASET_DIR}/cifar100')
# CUB: PARENT of CUB_200_2011 (code joins root/'CUB_200_2011'/... itself).
cub_root = _os.environ.get('SIMGCD_CUB_ROOT', 'D:/data')
# Cars: dir holding devkit/ + cars_train/ + cars_test/ (official) or
# anno_{train,test}.csv + car_data/car_data/{train,test} (Kaggle repack).
car_root = _os.environ.get('SIMGCD_SCARS_ROOT', '${DATASET_DIR}/cars')
aircraft_root = _os.environ.get('SIMGCD_AIRCRAFT_ROOT', '${DATASET_DIR}/fgvc-aircraft-2013b')
herbarium_dataroot = _os.environ.get('SIMGCD_HERBARIUM_ROOT', '${DATASET_DIR}/herbarium_19')
imagenet_root = _os.environ.get('SIMGCD_IMAGENET_ROOT', '${DATASET_DIR}/ImageNet')
# RP2k (natural imbalance). Local Windows default: D:/data/RP2k.
rp2k_root = _os.environ.get('SIMGCD_RP2K_ROOT', 'D:/data/RP2k')

# OSR Split dir
osr_split_dir = 'data/ssb_splits'

# -----------------
# OTHER PATHS
# -----------------
exp_root = 'dev_outputs'  # All logs and checkpoints will be saved here
