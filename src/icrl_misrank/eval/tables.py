"""Turn per-task outcome arrays into tidy result tables."""
from __future__ import annotations

import numpy as np
import pandas as pd


def task_frame(tasks, metrics: dict[str, np.ndarray], **ids) -> pd.DataFrame:
    df = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in metrics.items()})
    df.insert(0, "task_id", tasks.task_ids)
    df.insert(1, "regime", tasks.regime)
    if hasattr(tasks, "b"):
        df.insert(2, "b", tasks.b)
    for i, (k, v) in enumerate(ids.items()):
        df.insert(i, k, v)
    return df


def branch_frames(tasks, branches: dict[str, dict], **ids) -> pd.DataFrame:
    return pd.concat([task_frame(tasks, m, branch=name, **ids) for name, m in branches.items()], ignore_index=True)
