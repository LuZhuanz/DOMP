from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .model import ModelConfig


@dataclass(frozen=True)
class Checkpoint:
    directory: Path
    prefix: str = ""

    def path(self, name: str) -> Path:
        return self.directory / f"{self.prefix}{name}"

    @property
    def run_dir(self) -> Path:
        return self.directory.parent if self.directory.name == "checkpoints" else self.directory

    def state(self) -> dict:
        return json.loads(self.path("train_state.json").read_text(encoding="utf-8"))

    def complete(self) -> bool:
        if self.path('save.pending').exists():
            return False
        names = ["model.pt", "optimizer.pt", "model_config.json", "train_state.json"]
        if not all(self.path(name).is_file() for name in names):
            return False
        return not self.state().get("data_stream") or self.path("runtime.pt").is_file()


def find_checkpoint(path: Path) -> Checkpoint:
    if path.is_file():
        if not path.name.endswith("model.pt"):
            raise ValueError("resume-from must be a model.pt / step_N_model.pt file or a training directory")
        checkpoint = Checkpoint(path.parent, path.name.removesuffix("model.pt"))
        if not checkpoint.complete():
            raise FileNotFoundError(f"incomplete checkpoint: {path}")
        return checkpoint
    candidates = [Checkpoint(path)]
    candidates.extend(Checkpoint(p.parent, p.name.removesuffix("train_state.json"))
                      for p in (path / "checkpoints").glob("step_*_train_state.json"))
    complete = [c for c in candidates if c.complete()]
    if not complete:
        raise FileNotFoundError(f"no complete checkpoint found in {path}")
    return max(complete, key=lambda c: (int(c.state()["steps"]), c.prefix == ""))


def restore_rng(checkpoint: Checkpoint) -> None:
    runtime = torch.load(checkpoint.path("runtime.pt"), map_location="cpu", weights_only=True)
    random.setstate(runtime["python_rng"])
    torch.set_rng_state(runtime["torch_rng"])
    if runtime["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(runtime["cuda_rng"])


def save_checkpoint(checkpoint: Checkpoint, model_config: ModelConfig, model, optimizer, state: dict) -> None:
    checkpoint.directory.mkdir(parents=True, exist_ok=True)
    checkpoint.path('save.pending').touch()
    runtime = {"python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    for name, value in [("model.pt", model.state_dict()), ("optimizer.pt", optimizer.state_dict()), ("runtime.pt", runtime)]:
        tmp = checkpoint.path(name + ".tmp")
        torch.save(value, tmp)
        tmp.replace(checkpoint.path(name))
    for name, value in [("model_config.json", asdict(model_config)), ("train_state.json", state)]:
        tmp = checkpoint.path(name + ".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(checkpoint.path(name))
    checkpoint.path('save.pending').unlink()
