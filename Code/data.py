from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from Bio.Align import PairwiseAligner
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Batch, Data


ROOT = Path(__file__).resolve().parents[1]
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class Peptide:
    name: str
    sequence: str
    label: int


def read_fasta(path: Path) -> list[Peptide]:
    records = []
    name = None
    parts = []

    def add_record():
        sequence = "".join(parts).upper()
        if not sequence or not set(sequence) <= AMINO_ACIDS:
            raise ValueError(f"{path}: {name!r} must contain only the 20 canonical residues")
        prefix = name.lower()[:3]
        if prefix not in {"pos", "neg"}:
            raise ValueError(f"{path}: {name!r} must start with pos or neg")
        records.append(Peptide(name, sequence, int(prefix == "pos")))

    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    add_record()
                name, parts = line[1:].strip(), []
            elif line:
                if name is None:
                    raise ValueError(f"{path}: expected a FASTA header before a sequence")
                parts.append("".join(line.split()))
    if name is not None:
        add_record()
    if not records or len({record.name for record in records}) != len(records):
        raise ValueError(f"{path}: expected a nonempty FASTA with unique headers")
    return records


def edit_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner(mode="global")
    aligner.match_score = 0
    aligner.mismatch_score = -1
    aligner.open_gap_score = -1
    aligner.extend_gap_score = -1
    return aligner


def grouped_split(records: list[Peptide], similarity: float, seed: int, fold: int = 0):
    """Group connected components under normalized edit similarity."""
    aligner = edit_aligner()
    sequences = [record.sequence for record in records]
    lengths = list(map(len, sequences))
    parents = list(range(len(sequences)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for i, sequence in enumerate(sequences):
        for j in range(i):
            max_edits = (1 - similarity) * max(lengths[i], lengths[j]) + 1e-9
            if abs(lengths[i] - lengths[j]) > max_edits or root(i) == root(j):
                continue
            if -aligner.score(sequence, sequences[j]) <= max_edits:
                parents[root(i)] = root(j)

    groups = np.array([root(i) for i in range(len(records))])
    labels = np.array([record.label for record in records])
    folds = min(5, *(len(set(groups[labels == label])) for label in (0, 1)))
    if folds < 2:
        raise ValueError("The training FASTA needs at least two sequence groups per class")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    valid_folds = []
    for train, valid in splitter.split(labels, labels, groups):
        if len(set(labels[train])) == len(set(labels[valid])) == 2:
            valid_folds.append((train, valid))
    if not 0 <= fold < len(valid_folds):
        raise ValueError(f"Validation fold {fold} is unavailable; found {len(valid_folds)} valid folds")
    train, valid = valid_folds[fold]
    return train, valid, groups


def nearest_similarities(records: list[Peptide], reference: list[Peptide]) -> np.ndarray:
    aligner = edit_aligner()
    similarities = []
    reference_sequences = list({record.sequence for record in reference})
    for record in records:
        best = 0.0
        length = len(record.sequence)
        for sequence in reference_sequences:
            longest = max(length, len(sequence))
            upper_bound = min(length, len(sequence)) / longest
            if upper_bound > best:
                best = max(best, 1 + aligner.score(record.sequence, sequence) / longest)
        similarities.append(best)
    return np.array(similarities)


def esm_embeddings(
    records: list[Peptide], model_name: str, cache_dir: Path, device: torch.device, batch_size: int,
    cache_only: bool = False,
) -> dict[str, torch.Tensor]:
    sequences = sorted({record.sequence for record in records}, key=lambda seq: (len(seq), seq))
    model_path = Path(model_name)
    identity = model_name
    if model_path.is_file():
        stat = model_path.stat()
        identity = f"{model_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    elif model_path.is_dir():
        files = sorted(path for path in model_path.iterdir() if path.is_file())
        identity = "\n".join(
            f"{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}" for path in files
        )
    fingerprint = hashlib.sha256("\n".join([identity, *sequences]).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"esm_{fingerprint}.pt"
    if cache_path.is_file():
        print(f"Loading ESM-2 features from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    if cache_only:
        raise FileNotFoundError(f"No cached ESM features for the requested sequences and checkpoint: {cache_path}")

    print(f"Extracting {model_name} features for {len(sequences)} sequences", flush=True)
    huggingface = model_path.is_dir() or model_name.startswith("hf:")
    if huggingface:
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        source = model_name.removeprefix("hf:")
        encoder_config = AutoConfig.from_pretrained(source)
        protein_t5 = encoder_config.model_type == "t5"
        if protein_t5:
            from transformers import T5EncoderModel, T5Tokenizer
            tokenizer = T5Tokenizer.from_pretrained(source, do_lower_case=False, legacy=True)
            encoder = T5EncoderModel.from_pretrained(source, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32)
        else:
            tokenizer = AutoTokenizer.from_pretrained(source)
            encoder = AutoModel.from_pretrained(source, add_pooling_layer=False)
            if encoder.config.model_type != "esm" or encoder.config.position_embedding_type != "rotary":
                raise ValueError("Select an ESM-2 or protein T5 checkpoint")
    else:
        import esm

        encoder, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        if not isinstance(encoder, esm.model.esm2.ESM2):
            raise ValueError("Select an ESM-2 checkpoint")
        convert = alphabet.get_batch_converter()
    encoder.eval().to(device).requires_grad_(False)
    embeddings = {}
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            if huggingface:
                inputs = [" ".join(sequence) for sequence in batch] if protein_t5 else batch
                tokens = tokenizer(inputs, padding=True, return_tensors="pt", return_special_tokens_mask=True)
                residues = tokens.pop("special_tokens_mask").eq(0) & tokens["attention_mask"].bool()
                hidden = encoder(**{key: value.to(device) for key, value in tokens.items()}).last_hidden_state.float().cpu()
                for row, sequence in enumerate(batch):
                    embedding = hidden[row, residues[row]]
                    if embedding.size(0) != len(sequence):
                        raise ValueError("Protein tokenization does not align with the peptide residues")
                    if not torch.isfinite(embedding).all():
                        raise ValueError("Protein encoder produced nonfinite residue representations")
                    embeddings[sequence] = embedding.clone()
            else:
                _, _, tokens = convert([(str(i), seq) for i, seq in enumerate(batch)])
                layer = encoder.num_layers
                hidden = encoder(tokens.to(device), repr_layers=[layer])["representations"][layer].cpu()
                for row, sequence in enumerate(batch):
                    offset = int(alphabet.prepend_bos)
                    embeddings[sequence] = hidden[row, offset : offset + len(sequence)].clone()

    with NamedTemporaryFile(dir=cache_dir, prefix=".esm_", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        with temporary_path.open("wb") as handle:
            torch.save(embeddings, handle)
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return embeddings


class PeptideGraph(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key in {"atom_to_residue", "residue_edge_index"}:
            return self.residue_features.size(0)
        return super().__inc__(key, value, *args, **kwargs)


class PepMNetFeatures:
    def __init__(self, bidirectional_residues: bool, residue_view: str = "pepmnet", bidirectional_atoms: bool = False,
                 residue_window: int = 1, residue_knn: int = 0, residue_edge_features: str = "none"):
        from residue_graph import EDGE_DIMS

        if residue_view not in {"pepmnet", "rich"}:
            raise ValueError("Residue view must be pepmnet or rich")
        if residue_window < 1 or residue_knn < 0 or residue_edge_features not in EDGE_DIMS:
            raise ValueError("Invalid residue graph configuration")
        self.residue_window, self.residue_knn = residue_window, residue_knn
        self.residue_edge_features = residue_edge_features
        self.residue_edge_dim = EDGE_DIMS[residue_edge_features]
        self.residue_view = residue_view
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from Tools.PepMNet.src.aminoacids_features import get_aminoacid_features
        from Tools.PepMNet.src.utils import get_amino_indices, get_edge_indices, get_features, peptide_to_helm

        # The original lookup builder uses a deprecated RDKit accessor repeatedly
        # on fixed reference molecules. Retain its values without flooding logs.
        with rdBase.BlockLogs():
            self.atom_features, self.bond_features = get_features()
        residue_features = get_aminoacid_features()
        self.residue_features = {}
        self.peptide_to_helm = peptide_to_helm
        self.get_edge_indices = get_edge_indices
        self.get_amino_indices = get_amino_indices
        for amino in AMINO_ACIDS:
            molecule = self.molecule(amino)
            properties = ProteinAnalysis(amino)
            key = "_".join(str(round(value, 4)) for value in (
                Descriptors.MolWt(molecule), properties.aromaticity(), properties.gravy(),
                properties.charge_at_pH(7), properties.isoelectric_point(),
                Crippen.MolLogP(molecule), float(molecule.GetNumAtoms()),
            ))
            self.residue_features[amino] = residue_features[key]
        self.bidirectional_residues = bidirectional_residues
        self.bidirectional_atoms = bidirectional_atoms
        self.rich_features = None
        if residue_view == "rich":
            raise ValueError("The optional DeepCPP rich feature view is not packaged; the final RAFCPEP model uses pepmnet.")

    def residue_matrix(self, sequence):
        base = np.stack([self.residue_features[amino] for amino in sequence]).astype(np.float32)
        if self.rich_features is not None:
            base = np.concatenate((base, self.rich_features(sequence, pH=7.4)), axis=1)
        return base

    def normalization_statistics(self):
        """Label-free feature scales from a uniform prior over the 20 canonical residues."""
        canonical = "".join(sorted(AMINO_ACIDS))
        features = self.residue_matrix(canonical).astype(np.float64)
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        if self.rich_features is not None:
            # Hydropathy difference depends on adjacent residues. Under independent
            # uniform residue draws its mean is zero and variance is twice Var(KD).
            offset = len(self.residue_features[canonical[0]])
            mean[offset + 2] = 0.0
            scale[offset + 2] = np.sqrt(2) * features[:, offset].std()
        return dict(mean=mean.tolist(), std=np.maximum(scale, 1e-6).tolist())

    def molecule(self, sequence):
        molecule = Chem.MolFromHELM(self.peptide_to_helm(sequence, "PEPTIDE1"))
        if molecule is None:
            raise ValueError("RDKit could not parse a peptide graph")
        return molecule

    @classmethod
    def from_options(cls, options):
        return cls(options.get("bidirectional_residue_edges", False), options.get("residue_view", "pepmnet"),
                   options.get("bidirectional_atom_edges", False), options.get("residue_window", 1),
                   options.get("residue_knn", 0), options.get("residue_edge_features", "none"))

    def __call__(self, records: list[Peptide], embeddings=None) -> dict[str, PeptideGraph]:
        from residue_graph import build_residue_edges

        graphs = {}
        for i, sequence in enumerate(dict.fromkeys(record.sequence for record in records)):
            molecule = self.molecule(sequence)
            atoms, bonds, mapping = [], [], []
            for atom in molecule.GetAtoms():
                key = "_".join(map(str, (
                    atom.GetAtomicNum(), int(atom.GetIsAromatic()), atom.GetDegree(),
                    atom.GetTotalNumHs(), atom.GetHybridization().real,
                    atom.GetValence(Chem.ValenceType.IMPLICIT) if hasattr(Chem, "ValenceType")
                    else atom.GetImplicitValence(),
                )))
                atoms.append(self.atom_features[key])
                mapping.append(atom.GetPDBResidueInfo().GetResidueNumber() - 1)
            for bond in molecule.GetBonds():
                key = "_".join(f"{value:.1f}" for value in (
                    bond.GetBondTypeAsDouble(), int(bond.IsInRing()), int(bond.GetIsConjugated()),
                    int(bond.GetIsAromatic()), int(bond.GetValenceContrib(bond.GetBeginAtom())),
                    int(bond.GetValenceContrib(bond.GetEndAtom())),
                ))
                bonds.append(self.bond_features[key])
            if set(mapping) != set(range(len(sequence))):
                raise ValueError(f"PepMNet residue mapping does not align with record {i}")
            residue_edges, residue_attributes = build_residue_edges(
                sequence, self.residue_window, self.residue_knn, self.bidirectional_residues,
                self.residue_edge_features, embeddings.get(sequence) if embeddings is not None else None)
            atom_edges = self.get_edge_indices(molecule)[0]
            bond_attributes = torch.tensor(np.stack(bonds), dtype=torch.float32)
            if self.bidirectional_atoms:
                atom_edges = torch.cat((atom_edges, atom_edges.flip(0)), dim=1)
                bond_attributes = torch.cat((bond_attributes, bond_attributes), dim=0)
            graphs[sequence] = PeptideGraph(
                x=torch.tensor(np.stack(atoms), dtype=torch.float32),
                edge_index=atom_edges,
                edge_attr=bond_attributes,
                atom_to_residue=torch.tensor(mapping, dtype=torch.long),
                residue_features=torch.tensor(self.residue_matrix(sequence), dtype=torch.float32),
                residue_edge_index=residue_edges,
                residue_edge_attr=residue_attributes,
            )
        return graphs


class PeptideDataset:
    def __init__(self, records, embeddings, graphs):
        self.records = records
        self.embeddings = embeddings
        self.graphs = graphs

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        sequence = record.sequence
        embedding = self.embeddings[sequence] if self.embeddings is not None else None
        graph = self.graphs[sequence] if self.graphs is not None else None
        return embedding, graph, len(sequence), record.label


def collate_examples(examples):
    embeddings, graphs, lengths, labels = zip(*examples)
    padded = pad_sequence(embeddings, batch_first=True) if embeddings[0] is not None else None
    graph_batch = Batch.from_data_list(graphs) if graphs[0] is not None else None
    return padded, graph_batch, lengths, torch.tensor(labels, dtype=torch.float32)
