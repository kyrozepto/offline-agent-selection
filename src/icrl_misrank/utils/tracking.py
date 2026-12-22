"""Local JSONL tracking with optional W&B support."""
from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

from .io import append_jsonl
from .platform import detect_platform, environment_info

DEFAULT_ENTITY = None
DEFAULT_PROJECT = "offline-agent-selection"


def _has_wandb_credentials() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    netrc = Path.home() / ".netrc"
    try:
        return netrc.exists() and "api.wandb.ai" in netrc.read_text()
    except OSError:
        return False


def _new_run_id() -> str:
    """A W&B run id. ``wandb.util.generate_id`` is gone from recent SDKs, so fall back to the same 8-character format."""
    try:
        import wandb

        return wandb.util.generate_id()
    except AttributeError:
        import secrets
        import string

        return "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(8))


class Tracker:
    """Thin wrapper around a W&B run that degrades to local logging."""

    def __init__(
        self,
        cfg: dict,
        job_type: str,
        name: str,
        run_dir: str | Path,
        group: str | None = None,
        tags: Iterable[str] = (),
        resume: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.run = None
        self._start = time.time()

        tcfg = cfg.get("tracking", {}) or {}
        mode = os.environ.get("WANDB_MODE", tcfg.get("mode", "online"))
        enabled = bool(tcfg.get("enabled", True)) and mode != "disabled"
        if enabled:
            try:
                import wandb  # noqa: F401
            except ImportError:
                warnings.warn("wandb is not installed; logging locally only")
                enabled = False
        if enabled and mode == "online" and not _has_wandb_credentials():
            warnings.warn("No W&B credentials found; logging in offline mode (sync later with `wandb sync`).")
            mode = "offline"

        if enabled:
            import wandb

            id_file = self.run_dir / "wandb_id.txt"
            run_id = id_file.read_text().strip() if (resume and id_file.exists()) else _new_run_id()
            id_file.write_text(run_id)
            env = environment_info()
            all_tags = sorted({*tags, detect_platform(), *(env.get("gpu_names") or ["cpu"])[:1]})
            self.run = wandb.init(
                entity=os.environ.get("WANDB_ENTITY", tcfg.get("entity", DEFAULT_ENTITY)),
                project=os.environ.get("WANDB_PROJECT", tcfg.get("project", DEFAULT_PROJECT)),
                name=name,
                group=group,
                job_type=job_type,
                tags=[t[:64] for t in all_tags],
                config={**cfg, "_env": env},
                dir=str(self.run_dir),
                mode=mode,
                id=run_id,
                resume="allow",
            )

    @property
    def enabled(self) -> bool:
        return self.run is not None

    @property
    def url(self) -> str | None:
        return getattr(self.run, "url", None) if self.run is not None else None

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        row = {"_time": round(time.time() - self._start, 3), **metrics}
        if step is not None:
            row["_step"] = step
        append_jsonl(row, self.metrics_path)
        if self.run is not None:
            self.run.log(metrics, step=step)

    def summary(self, **values: Any) -> None:
        append_jsonl({"_summary": values}, self.metrics_path)
        if self.run is not None:
            for key, value in values.items():
                self.run.summary[key] = value

    def log_table(self, key: str, df) -> None:
        if self.run is not None:
            import wandb

            self.run.log({key: wandb.Table(dataframe=df.head(10000))})

    def log_artifact(self, paths: Iterable[str | Path], name: str, type_: str,
                     aliases: Iterable[str] = (), metadata: dict | None = None) -> None:
        if self.run is None:
            return
        import wandb

        art = wandb.Artifact(name=name, type=type_, metadata=metadata or {})
        for path in paths:
            path = Path(path)
            if path.is_dir():
                art.add_dir(str(path), name=path.name)
            elif path.exists():
                art.add_file(str(path), name=path.name)
        self.run.log_artifact(art, aliases=list(aliases))

    def log_image(self, key: str, path: str | Path) -> None:
        if self.run is not None:
            import wandb

            self.run.log({key: wandb.Image(str(path))})

    def finish(self, exit_code: int = 0) -> None:
        if self.run is not None:
            self.run.finish(exit_code=exit_code)
            self.run = None


def eval_artifact_name(experiment: str, run_name: str, phase: str) -> str:
    raw = f"eval-{experiment}-{run_name}-{phase}"
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in raw)


def result_files(out_dir: str | Path) -> list[Path]:
    """Evaluation outputs worth sharing (tables, json, curves) - never the local wandb folder."""
    out_dir = Path(out_dir)
    files = [p for p in out_dir.iterdir() if p.is_file() and p.suffix in (".gz", ".json", ".md") and p.name != "metrics.jsonl"]
    if (out_dir / "curves").is_dir():
        files.append(out_dir / "curves")
    if (out_dir / "DONE").exists():
        files.append(out_dir / "DONE")
    return files
