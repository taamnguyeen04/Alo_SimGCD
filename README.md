# Acknowledgements

The codebase is largely built on this repo: https://github.com/sgvaze/generalized-category-discovery.

# simgcd-fix-v1 (ProtoTail on SimGCD)

See `HUONG_DAN_AGENT_SIMGCD.md` for what was fixed, how to verify
(`python -m pytest -q tests/` and `python tests/smoke_train_cpu.py`, CPU only)
and how to launch on Kaggle (`kaggle_push.py`). Report LAST-epoch numbers
from `outputs/simgcd/log/<run>/final_metrics.json`; never the ORACLE lines.
