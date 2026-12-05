"""Predict CPP probabilities for unlabeled peptide sequences in FASTA format."""
import argparse
from pathlib import Path
from common import ROOT, add_runtime_arguments, device_from_name, load_model, prediction_fasta, prepare_data, predict_scores, save_predictions, validate_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-fasta", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "Models/rafcpep.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/predictions.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    add_runtime_arguments(parser)
    args = parser.parse_args()
    validate_runtime(parser, args)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = device_from_name(args.device)
    records = prediction_fasta(args.input_fasta)
    model, saved = load_model(args.checkpoint, device)
    dataset = prepare_data(records, args, device)
    scores = predict_scores(model, dataset, args.batch_size, device)
    save_predictions(args.output, records, scores, float(saved.get("threshold", 0.5)))
    print(f"Saved {len(records)} predictions to {args.output}")


if __name__ == "__main__":
    main()
