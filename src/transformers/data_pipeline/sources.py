"""Raw dataset row sources: injected iterables, local files, or the hub."""

from __future__ import annotations

import csv
import json
import random
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ..config import Config


def _read_local_dataset(path: str | Path) -> Iterator[Any]:
    """Read a local JSONL/JSON/CSV/TSV file instead of downloading OPUS."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".jsonl":
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)
        return

    if suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            if all(isinstance(value, (list, tuple)) for value in payload.values()):
                length = len(next(iter(payload.values())))
                for index in range(length):
                    yield {key: value[index] for key, value in payload.items()}
            else:
                yield payload
            return
        yield from payload
        return

    if suffix in {".csv", ".tsv"}:
        delimiter = "," if suffix == ".csv" else "\t"
        with source.open(encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle, delimiter=delimiter)
        return

    raise ValueError(f"unsupported local dataset file: {source}")


def _iter_raw_rows(cfg: Config, dataset: Any | None) -> Iterator[Any]:
    """Yield raw dataset rows from an injected object, a file, or the hub."""

    if dataset is not None:
        if isinstance(dataset, Mapping):
            translation = dataset.get("translation")
            if isinstance(translation, Mapping):
                yield dataset
                return
            if all(isinstance(value, (list, tuple)) for value in dataset.values()):
                length = len(next(iter(dataset.values())))
                for index in range(length):
                    yield {key: value[index] for key, value in dataset.items()}
                return
            yield dataset
            return
        yield from dataset
        return

    if cfg.dataset_path:
        yield from _read_local_dataset(cfg.dataset_path)
        return

    # Imported lazily so unit tests and offline use do not need ``datasets``.
    # Read the published Parquet directly. The datasets package imports the
    # separate Hugging Face transformers library, which shares our package name.
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    filename = f"{cfg.dataset_config}/{cfg.dataset_split}-00000-of-00001.parquet"
    path = hf_hub_download(repo_id=cfg.dataset_name, filename=filename, repo_type="dataset")
    rows = parquet.read_table(path).to_pylist()
    random.Random(cfg.split_seed).shuffle(rows)
    yield from rows
