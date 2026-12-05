# RAFCPEP

RAFCPEP is a single neural-network model for predicting cell-penetrating peptides (CPPs) from amino-acid sequences. It combines frozen ESM-2 150M residue representations with a hierarchical molecular graph derived from PepMNet-style features. Atom-level NNConv and residue-level GINE encoders are integrated with one local, single-head cross-attention module and a prediction head.

![RAFCPEP architecture](Figures/workflow.png)


## Installation

Create a Python 3.10 environment and install PyTorch appropriate for your operating system and accelerator following [PyTorch's installation instructions](https://pytorch.org/get-started/locally/). Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The pinned versions record the environment used for archive validation: Python 3.10.21, PyTorch 2.11.0 with CUDA 12.8, PyTorch Geometric 2.8.0.post1, and the other versions listed in `requirements.txt`. Wheel availability depends on the platform. CUDA is optional; `--device cpu` selects CPU. CPU inference can be slower.

The first prediction, evaluation or training run downloads the frozen [ESM-2 150M model](https://huggingface.co/facebook/esm2_t30_150M_UR50D) and tokenizer into the Hugging Face cache. The default revision is pinned to `a695f6045e2e32885fa60af20c13cb35398ce30c`, matching the archived backbone. A network connection and sufficient disk space are needed for the initial download. To use an existing Hugging Face-format local copy, pass `--esm-dir /path/to/esm2_t30_150M_UR50D`. Extracted embeddings are cached under `cache/` by default; use `--cache-dir` to change this location.

## Predict peptide sequences

Use a FASTA file with unique IDs and sequences containing the 20 canonical amino acids. Prediction input needs no labels:

```bash
python Code/predict.py \
  --input-fasta Data/example.fasta \
  --output outputs/predictions.csv \
  --device auto
```

The CSV contains the sequence, CPP probability, binary prediction, class name and threshold. A probability greater than or equal to 0.5 is classified as CPP. To use an existing backbone or a different single task checkpoint, add `--esm-dir /path/to/esm` or `--checkpoint /path/to/checkpoint.pt`.

## Evaluate the benchmark

```bash
python Code/evaluate.py \
  --test-fasta Data/test.fasta \
  --checkpoint Models/rafcpep.pt \
  --output-dir outputs/evaluation \
  --device auto
```

Labeled FASTA record IDs must begin with `pos` for CPP or `neg` for non-CPP. Evaluation saves `predictions.csv` and `metrics.json`; AUPRC is computed as average precision. The bundled benchmark split is identical to the data distributed with [DeepCPP](https://github.com/GGCL7/DeepCPP): 1,960 training records and 492 test records, balanced by class.

The archived single-checkpoint result at threshold 0.5 is:

|    ACC |    SEN |    SPC |    MCC |  AUROC | AUPRC (AP) |
| -----: | -----: | -----: | -----: | -----: | ---------: |
| 0.8740 | 0.8659 | 0.8821 | 0.7481 | 0.9278 |     0.9333 |

The model was trained on the training split without a validation split or test samples in the optimizer. This checkpoint was subsequently selected in an experiment that inspected benchmark test results, so these figures should not be presented as an unbiased estimate from a test set untouched by model selection. Independent external evaluation is needed to assess generalization. Results may vary slightly across hardware or library versions.

## Train a model

```bash
python Code/train.py \
  --train-fasta Data/train.fasta \
  --output-dir outputs/training \
  --device auto
```

The script initializes task-network weights randomly, keeps ESM frozen, trains on all supplied records, and saves the last epoch as `checkpoint.pt` plus `training.json`. It does not use a validation set or inspect test data. Defaults reproduce the archived recipe: seed 2026, 30 epochs, batch size 32, AdamW learning rate 0.00025, weight decay 0.001, positive-class weight 1.7, label smoothing 0.02, and hard-negative pairwise ranking weight 0.1; the cosine scheduler has a 45-epoch horizon. Edit copies of `Config/training.json` and `Config/architecture.json` and pass `--config` or `--architecture` for experiments. Changes to architecture or graph construction require a compatible retrained checkpoint. Identical weights or metrics across environments are not guaranteed.

Evaluate a newly trained checkpoint with `--checkpoint outputs/training/checkpoint.pt`. Runtime data, generated weights and caches are excluded by `.gitignore`.

## Data and third-party materials

The benchmark files in `Data/` preserve the published DeepCPP split and record order. The local DeepCPP repository did not contain an explicit data license; confirm the original data terms before redistributing these files publicly. The molecular feature utilities in `Tools/PepMNet/` retain the upstream [PepMNet](https://github.com/danielgarzonotero/PepMNet) MIT license. ESM is provided separately by its authors; its license is reproduced in `Third_party/ESM_LICENSE`. No project-wide license or publication citation is asserted here until the authors choose one.
