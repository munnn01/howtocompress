from __future__ import annotations

import subprocess
import sys

from src.utils.paths import get_repo_root

configs_dir = get_repo_root() / "configs"
configs = sorted(configs_dir.glob("*.yaml"))

for config in configs:
    subprocess.run(
        [sys.executable, str(get_repo_root() / "train_mb_det.py"), "--config", str(config)],
        check=True,
    )
