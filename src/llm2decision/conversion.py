"""Convert a Hugging Face model, directory, or pinned ID to a decision model."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ._runtime.download import MODELS, download, verify

_IDS = {spec["repo"].lower(): key for key, spec in MODELS.items()}
_PATH = str | os.PathLike[str]


def _require_runtime() -> None:
    missing = [
        m
        for m in ("torch", "tokenizers", "safetensors")
        if importlib.util.find_spec(m) is None
    ]
    if missing:
        raise ImportError(
            f"Missing {', '.join(missing)}. From the project root run: python -m pip install '.[convert]'."
        )


def _reference_key(model):
    """Use the original exact CPU recipe only for known reference checkpoints.

    These keys are a fast path, never a model support list. All other sources
    go through structural discovery, including loaded Transformers objects.
    """
    if not isinstance(model, (str, os.PathLike)) or not sys.platform.startswith(
        "linux"
    ):
        return None
    path = Path(model).expanduser()
    if path.is_dir():
        if (path / "export.json").is_file():
            raise ValueError(
                "Already converted. Use DecisionModel.from_pretrained() on this export."
            )
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"Expected config.json in {path}.")
        for key, spec in MODELS.items():
            config = spec["files"]["config.json"]
            if verify(path / "config.json", config) and all(
                (path / name).is_file() and verify(path / name, meta)
                for name, meta in spec["files"].items()
            ):
                return key
        return None
    if (
        not isinstance(model, str)
        or path.is_absolute()
        or str(model).startswith((".", "~"))
    ):
        raise FileNotFoundError(f"Local checkpoint directory not found: {model}")
    if shutil.which("curl") is None:
        return None
    return _IDS.get(model.lower(), model if model in MODELS else None)


def _reference_convert(model, key, destination, jobs, cache_dir):
    from ._runtime.export import export

    src = Path(model).expanduser()
    if not src.is_dir():
        base = (
            Path(cache_dir)
            if cache_dir is not None
            else Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "llm2decision"
        )
        src = download(key, base)
    provenance = {"source": MODELS[key]["repo"], "revision": MODELS[key]["rev"]}
    with TemporaryDirectory(prefix="llm2decision-fit-") as work:
        fit = Path(work) / "fit"
        _fit(key, src.resolve(), fit, jobs)
        export(key, destination, fit, source_dir=src.resolve(), provenance=provenance)


def _fit(key, source, folder, jobs):
    # A fresh process isolates thread settings and releases full-model buffers
    # before the exported model is opened, even across repeated conversions.
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MALLOC_ARENA_MAX="3",
    )
    command = [
        sys.executable,
        "-m",
        "llm2decision._runtime.calibrate",
        key,
        "--source",
        str(source),
        "--out",
        str(folder),
        "--jobs",
        str(jobs),
    ]
    proc = subprocess.run(command, env=env, stdout=subprocess.DEVNULL, check=False)
    if proc.returncode:
        raise RuntimeError(
            f"Calibration failed (exit {proc.returncode}). See the worker output."
        )
    policy = json.loads((folder / f"{key}.json").read_text())
    if policy["status"] != "selected":
        raise ValueError("No supported cut: " + policy.get("reason", "undetected"))


def _new_dir(directory: _PATH) -> Path:
    path = Path(directory).expanduser()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Choose a new output directory. Already exists: {path}")
    return path.resolve()


class DecisionModel:
    """Load a physically truncated decoder and a binary readout from an export."""

    def __init__(self, directory: _PATH):
        from ._runtime.decision import DecisionModel as Backend

        self.path = Path(directory).expanduser().resolve()
        self._temporary = None
        manifest = self.path / "export.json"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Missing export.json in {self.path}. Convert the full model first."
            )
        info = json.loads(manifest.read_text(encoding="utf8"))
        key = info["key"]
        self.selection = info.get("selection", "auto")
        self.backend = info.get("backend", "reference")
        _require_runtime()
        if self.backend == "transformers":
            from .hf import HFDecision

            self._model = HFDecision(self.path, info)
            self.depth = info["depth"]
            self.total_layers = info["full_blocks"]
            self.num_parameters = self._model.params
            policy_file = self.path / "policy.json"
        elif self.backend == "reference" and key in MODELS:
            self._model = Backend(
                key, self.path / "refit", source_dir=self.path / "raw" / key
            )
            self.depth = self._model.runtime.L
            self.total_layers = self._model.runtime.total
            self.num_parameters = self._model.runtime.params
            policy_file = self.path / "refit" / f"{key}.json"
        else:
            raise ValueError("Unrecognized export format")
        if (self.depth, self.total_layers, self.num_parameters) != (
            info["depth"],
            info["full_blocks"],
            info["params"],
        ):
            raise ValueError("Export manifest and checkpoint disagree.")
        self.policy = json.loads(policy_file.read_text())
        if self.selection == "auto" and self.depth != self.policy["selected"]:
            raise ValueError("Auto-selected depth and exported prefix disagree.")

    @classmethod
    def from_pretrained(cls, directory: _PATH) -> DecisionModel:
        """Open a portable export using installed code. No calibration or network access."""
        return cls(directory)

    def predict(self, question: str, lang: str = "en") -> dict[str, Any]:
        """Return a decision, native-language label, uncalibrated margin and model size."""
        if self._model is None:
            raise RuntimeError("This decision model has been closed.")
        return self._model.predict(question, lang)

    __call__ = predict

    def save_pretrained(self, directory: _PATH) -> Path:
        """Copy a portable export into a new directory."""
        if self._model is None:
            raise RuntimeError("This decision model has been closed.")
        dst = _new_dir(directory)
        if self.path in dst.parents:
            raise ValueError("Choose a destination outside the current export.")
        dst.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=dst.parent) as tmp:
            staged = Path(tmp) / "model"
            shutil.copytree(
                self.path, staged, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
            staged.rename(dst)
        return dst

    def close(self):
        """Release mapped blocks and remove only implicitly created temporary exports."""
        self._model = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def convert(
    model: Any,
    tokenizer: Any = None,
    *,
    output_dir: _PATH | None = None,
    jobs: int = 4,
    cache_dir: _PATH | None = None,
    batch_size: int = 8,
    block_path: str | None = None,
    depth: int | None = None,
    revision: str | None = None,
) -> DecisionModel:
    """Cut a causal LM into a binary model, automatically choosing depth by default.

    Pass a Hugging Face model ID, local checkpoint, or an in-memory causal LM
    alongside its tokenizer. block_path names the stack relative to the base
    model. depth explicitly sets the retained block count and is labeled manual.
    Without output_dir the result owns a private temporary export.
    """
    for name, value in (
        ("jobs", jobs),
        ("batch_size", batch_size),
        ("depth", depth if depth is not None else 1),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    destination = _new_dir(output_dir) if output_dir is not None else None
    if not isinstance(model, (str, os.PathLike)):
        if not hasattr(model, "base_model"):
            raise TypeError(
                "Pass a model ID, local checkpoint or Transformers causal LM."
            )
        if tokenizer is None:
            raise TypeError("Pass tokenizer=... with a loaded causal LM.")
    key = (
        _reference_key(model)
        if tokenizer is None
        and block_path is None
        and revision is None
        and depth is None
        else None
    )
    _require_runtime()
    temp = None
    if destination is None:
        temp = TemporaryDirectory(prefix="llm2decision-export-")
        destination = Path(temp.name) / "model"
    try:
        if key:
            _reference_convert(model, key, destination, jobs, cache_dir)
        else:
            from .hf import build

            if isinstance(model, str) and model in MODELS and not Path(model).is_dir():
                model = MODELS[model]["repo"]
            build(
                model,
                tokenizer,
                destination,
                cache_dir=cache_dir,
                batch_size=batch_size,
                block_path=block_path,
                depth=depth,
                revision=revision,
            )
        result = DecisionModel.from_pretrained(destination)
        result._temporary = temp
        return result
    except BaseException:
        if temp is not None:
            temp.cleanup()
        raise
