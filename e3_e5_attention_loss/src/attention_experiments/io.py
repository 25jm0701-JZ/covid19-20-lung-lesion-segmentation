import csv
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[2]
CONFIGS = EXP_DIR / "configs"
EXPERIMENTS = ("E3", "E4-fn07", "E4-symmetric", "E1-repro", "E2-shared", "E1-repro-b", "E2-shared-b")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_checkpoint(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def load_checkpoint(path, location="cpu"):
    return torch.load(path, map_location=location, weights_only=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_for(experiment):
    return read_json(CONFIGS / "shared.json") | read_json(CONFIGS / f"{experiment}.json")
