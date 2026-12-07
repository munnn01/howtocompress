from __future__ import annotations

import subprocess
import sys

from src.utils.paths import MOT17_SEQS, get_repo_root

q = 0.6
for seq in MOT17_SEQS:
    short = seq.replace("MOT", "").replace("-", "")
    name = f"exp-accmpeg-{short}-{q}q"
    subprocess.run(
        [
            sys.executable,
            str(get_repo_root() / "train_mb_det_accmpeg.py"),
            "--name",
            name,
            "--dataset",
            seq,
            "--quantile",
            str(q),
        ],
        check=True,
    )
