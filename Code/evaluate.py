"""Evaluate a model on labeled FASTA data and save per-sequence predictions."""
import argparse
from pathlib import Path
import numpy as np
from common import ROOT, add_runtime_arguments, device_from_name, load_model, prepare_data, predict_scores, save_predictions, validate_runtime, write_json
from data import read_fasta
from train_core import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-fasta", type=Path, default=ROOT / "Data/test.fasta")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "Models/rafcpep.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/evaluation")
    parser.add_argument("--batch-size", type=int, default=32)
    add_runtime_arguments(parser)
    args = parser.parse_args()
    validate_runtime(parser, args)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = device_from_name(args.device)
    records = read_fasta(args.test_fasta)
    model, saved = load_model(args.checkpoint, device)
    dataset = prepare_data(records, args, device)
    scores = predict_scores(model, dataset, args.batch_size, device)
    threshold = float(saved.get("threshold", 0.5))
    report = metrics(np.array([r.label for r in records]), np.array(scores), threshold)
    report["threshold"] = threshold
    save_predictions(args.output_dir / "predictions.csv", records, scores, threshold, with_labels=True)
    write_json(args.output_dir / "metrics.json", report)
    print(report)
    print(f"Saved evaluation to {args.output_dir}")


if __name__ == "__main__":
    main()
