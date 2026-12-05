"""Shared model, input, and feature preparation utilities."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import AMINO_ACIDS, Peptide, PepMNetFeatures, PeptideDataset, collate_examples, esm_embeddings
from model import CPPClassifier

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/esm2_t30_150M_UR50D"
ESM_REVISION = "a695f6045e2e32885fa60af20c13cb35398ce30c"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prediction_fasta(path):
    """Read unique, unlabeled FASTA entries; dummy labels are never exported."""
    records, name, parts = [], None, []

    def add_record():
        sequence = "".join(parts).upper()
        if not name or not sequence or not set(sequence) <= AMINO_ACIDS:
            raise ValueError(f"Invalid record {name!r}: use a nonempty ID and the 20 canonical amino acids.")
        records.append(Peptide(name, sequence, 0))

    with Path(path).open(encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    add_record()
                name, parts = line[1:].strip(), []
            elif line:
                if name is None:
                    raise ValueError("FASTA input must start with a header line (>ID).")
                parts.append("".join(line.split()))
    if name is not None:
        add_record()
    if not records or len({record.name for record in records}) != len(records):
        raise ValueError("Input FASTA must have at least one record and unique IDs.")
    return records


def device_from_name(name):
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu.")
    return device


def esm_source(local_directory):
    if local_directory:
        path = Path(local_directory).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"ESM directory does not exist: {path}")
        return str(path)
    from huggingface_hub import snapshot_download
    return snapshot_download(
        repo_id=MODEL_ID, revision=ESM_REVISION,
        allow_patterns=["config.json", "model.safetensors", "special_tokens_map.json",
                        "tokenizer_config.json", "tokenizer.json", "vocab.txt"],
    )


def prepare_data(records, args, device, settings=None):
    options = settings or read_json(ROOT / "Config/training.json")
    features = esm_embeddings(records, esm_source(args.esm_dir), Path(args.cache_dir).expanduser(), device, args.esm_batch_size)
    graphs = PepMNetFeatures.from_options(options)(records, features)
    return PeptideDataset(records, features, graphs)


def loader(dataset, batch_size, seed=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=seed is not None,
                      generator=torch.Generator().manual_seed(seed) if seed is not None else None,
                      collate_fn=collate_examples)


def load_model(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = CPPClassifier(**saved["model"]).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    return model, saved


def predict_scores(model, dataset, batch_size, device):
    scores = []
    with torch.no_grad():
        for embeddings, graph, lengths, _ in loader(dataset, batch_size):
            scores.extend(model(embeddings.to(device), graph.to(device), lengths).sigmoid().cpu().tolist())
    return scores


def save_predictions(path, records, scores, threshold, with_labels=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "sequence", "length"] + (["label"] if with_labels else []) + ["probability", "prediction", "predicted_class", "threshold"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record, score in zip(records, scores):
            row = {"id": record.name, "sequence": record.sequence, "length": len(record.sequence),
                   "probability": score, "prediction": int(score >= threshold),
                   "predicted_class": "CPP" if score >= threshold else "non-CPP", "threshold": threshold}
            if with_labels:
                row["label"] = record.label
            writer.writerow(row)


def add_runtime_arguments(parser):
    parser.add_argument("--esm-dir", type=Path, help="Local Hugging Face ESM-2 150M model directory; otherwise download the pinned revision")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache", help="Directory for extracted ESM embeddings")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, etc.")
    parser.add_argument("--esm-batch-size", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=2)


def validate_runtime(parser, args):
    if args.esm_batch_size < 1 or args.cpu_threads < 1:
        parser.error("--esm-batch-size and --cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
