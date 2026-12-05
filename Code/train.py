"""Train a single RAFCPEP model from random task weights with the archived fixed recipe."""
import argparse
import random
import time
from pathlib import Path
import numpy as np
import torch
from common import ROOT, add_runtime_arguments, device_from_name, loader, prepare_data, read_json, validate_runtime, write_json
from data import read_fasta
from losses import ClassificationLoss
from model import CPPClassifier
from recall_losses import RecallCompositeLoss
from train_core import run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-fasta", type=Path, default=ROOT / "Data/train.fasta")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/training")
    parser.add_argument("--config", type=Path, default=ROOT / "Config/training.json")
    parser.add_argument("--architecture", type=Path, default=ROOT / "Config/architecture.json")
    add_runtime_arguments(parser)
    args = parser.parse_args()
    validate_runtime(parser, args)
    device = device_from_name(args.device)
    options, architecture = read_json(args.config), read_json(args.architecture)
    records = read_fasta(args.train_fasta)
    dataset = prepare_data(records, args, device, options)
    seed = options["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    training_loader = loader(dataset, options["batch_size"], seed)
    model = CPPClassifier(**architecture).to(device)
    base = ClassificationLoss("bce_weighted", options["label_smoothing"], positive_weight=options["positive_weight"])
    criterion = RecallCompositeLoss(base, "pairwise", options["rank_weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=options["cosine_horizon"], eta_min=options["learning_rate"] * .05)
    history, start = [], time.monotonic()
    for epoch in range(1, options["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss, _, _ = run_epoch(model, training_loader, device, optimizer, criterion=criterion, clip_grad=options["clip_grad"])
        if not np.isfinite(loss):
            raise ValueError("Training produced a nonfinite loss")
        scheduler.step()
        history.append({"epoch": epoch, "training_loss": loss, "learning_rate": lr})
        print(f"Epoch {epoch}/{options['epochs']}: loss={loss:.6f}, lr={lr:.7g}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    details = {"initialization": "random", "training_records": len(records), "validation_records": 0,
               "test_accessed_during_training": False, "classifier_checkpoints_per_prediction": 1}
    torch.save({"model": architecture, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arguments": options, "epoch": options["epochs"], "threshold": options["threshold"], "refit": details},
               args.output_dir / "checkpoint.pt")
    write_json(args.output_dir / "training.json", {"settings": options, "architecture": architecture, "history": history,
               "device": str(device), "elapsed_seconds": time.monotonic() - start, **details})
    print(f"Saved checkpoint and history to {args.output_dir}")


if __name__ == "__main__":
    main()
