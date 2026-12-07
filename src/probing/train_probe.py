src/probing/train_probe.py

import argparse
import json
import logging
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# NOTE: we're deliberately using sklearn here instead of a learned probe
# because (1) it's faster, (2) it's easier to inspect coefficients,
# and (3) we don't want to overfit on the small number of checkpoints we have.
# A linear probe is the right tool when you're asking "is this information
# linearly encoded?" - not "can a network find it somewhere?"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


@dataclass
class ProbeConfig:
    activations_dir: str
    output_dir: str
    # these are the KL budget thresholds we used in run_ppo.py
    # "underoptimized" = early checkpoints (kl_budget < low_kl_threshold)
    # "overoptimized" = late checkpoints (kl_budget > high_kl_threshold)
    # we drop the middle to get a cleaner signal (similar to what
    # Cobbe et al. do when studying reward model overoptimization)
    low_kl_threshold: float = 2.0
    high_kl_threshold: float = 8.0
    n_folds: int = 5
    max_iter: int = 1000
    C: float = 0.1  # regularization - keep it strong since n_checkpoints << n_dims
    random_seed: int = 42
    # which layers to probe - None means all of them
    layers: Optional[list[int]] = None
    # mean-pool over sequence positions by default
    # alternative: just use the [BOS] token position
    pooling: str = "mean"


@dataclass
class LayerProbeResult:
    layer: int
    accuracy_mean: float
    accuracy_std: float
    auc_mean: float
    auc_std: float
    # L2 norm of learned coefficients - useful for ranking which
    # directions in activation space are driving the prediction
    coef_l2_norms: list[float]  # one per fold
    # top-k feature indices by coefficient magnitude (last fold only)
    # these index into the flattened activation vector
    top_features: list[int]
    n_samples_under: int
    n_samples_over: int


def load_activations(activations_dir: Path, pooling: str = "mean"):
    """
    Load activations saved by extract_activations.py.

    Expected directory layout:
        activations_dir/
            checkpoint_step_0100/
                layer_00.npy   # shape: (n_prompts, seq_len, d_model)
                layer_01.npy
                ...
                metadata.json  # contains kl_budget, step, checkpoint_path
            checkpoint_step_0200/
                ...

    Returns:
        activations: dict[layer_int -> np.ndarray of shape (n_checkpoints, d_model)]
        labels: np.ndarray of shape (n_checkpoints,) with values in {0, 1}
                0 = underoptimized, 1 = overoptimized
        kl_budgets: list[float] - for diagnostics / plotting
        checkpoint_names: list[str]
    """
    checkpoint_dirs = sorted(activations_dir.glob("checkpoint_step_*"))
    if len(checkpoint_dirs) == 0:
        raise FileNotFoundError(
            f"No checkpoint directories found in {activations_dir}. "
            "Did extract_activations.py run successfully?"
        )

    log.info(f"Found {len(checkpoint_dirs)} checkpoint directories")

    # first pass: collect metadata and decide which checkpoints to keep
    checkpoint_meta = []
    for cp_dir in checkpoint_dirs:
        meta_path = cp_dir / "metadata.json"
        if not meta_path.exists():
            log.warning(f"Skipping {cp_dir.name} - no metadata.json")
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        checkpoint_meta.append((cp_dir, meta))

    return checkpoint_meta


def build_dataset(
    checkpoint_meta: list,
    low_kl: float,
    high_kl: float,
    pooling: str,
):
    """
    Filter checkpoints by KL budget and pool activations across sequence positions.

    We drop the "middle" checkpoints (between low_kl and high_kl) because
    they're genuinely ambiguous - the reward hacking fingerprint, if it exists,
    should be clearest at the extremes.

    This is a deliberate design choice, not data snooping - we set the thresholds
    before looking at probe accuracy.
    """
    kept = []
    dropped_middle = 0

    for cp_dir, meta in checkpoint_meta:
        kl = meta["kl_budget"]
        if kl < low_kl:
            label = 0  # underoptimized
        elif kl > high_kl:
            label = 1  # overoptimized
        else:
            dropped_middle += 1
            continue
        kept.append((cp_dir, meta, label, kl))

    log.info(
        f"Dataset: {sum(1 for *_, l, _ in kept if l == 0)} underoptimized, "
        f"{sum(1 for *_, l, _ in kept if l == 1)} overoptimized, "
        f"{dropped_middle} dropped (middle KL range)"
    )

    if len(kept) == 0:
        raise ValueError(
            "No checkpoints remained after KL filtering. "
            "Check your thresholds or run more PPO steps."
        )

    # figure out which layers exist from the first checkpoint
    first_dir = kept[0][0]
    layer_files = sorted(first_dir.glob("layer_*.npy"))
    layer_indices = [int(f.stem.split("_")[1]) for f in layer_files]
    log.info(f"Found {len(layer_indices)} layers: {layer_indices}")

    # second pass: load activations per layer
    # shape per checkpoint, per layer: (n_prompts, seq_len, d_model)
    # we pool to (d_model,) and stack to (n_checkpoints, d_model)
    activations_by_layer = {layer: [] for layer in layer_indices}
    labels = []
    kl_budgets = []
    checkpoint_names = []

    for cp_dir, meta, label, kl in kept:
        for layer in layer_indices:
            layer_path = cp_dir / f"layer_{layer:02d}.npy"
            if not layer_path.exists():
                raise FileNotFoundError(
                    f"Expected {layer_path} but it doesn't exist. "
                    "Re-run extract_activations.py on this checkpoint."
                )
            act = np.load(layer_path)  # (n_prompts, seq_len, d_model)

            if pooling == "mean":
                # mean over both prompts and sequence positions
                # NOTE: this loses a lot of positional structure, but we're
                # asking a coarse question: "does the whole residual stream
                # look different?" not "where in the sequence?"
                pooled = act.mean(axis=(0, 1))  # (d_model,)
            elif pooling == "bos":
                # just take position 0 (BOS token), averaged over prompts
                pooled = act[:, 0, :].mean(axis=0)  # (d_model,)
            elif pooling == "last":
                # last token (useful for autoregressive decoders)
                pooled = act[:, -1, :].mean(axis=0)
            else:
                raise ValueError(f"Unknown pooling: {pooling}")

            activations_by_layer[layer].append(pooled)

        labels.append(label)
        kl_budgets.append(kl)
        checkpoint_names.append(cp_dir.name)

    # stack into arrays
    for layer in layer_indices:
        activations_by_layer[layer] = np.stack(activations_by_layer[layer])  # (N, d_model)

    labels = np.array(labels)
    kl_budgets = np.array(kl_budgets)

    return activations_by_layer, labels, kl_budgets, checkpoint_names, layer_indices


def train_probe_for_layer(
    X: np.ndarray,
    y: np.ndarray,
    config: ProbeConfig,
    layer: int,
) -> LayerProbeResult:
    """
    Train and evaluate a logistic regression probe on activations from one layer.

    Uses stratified k-fold so that class imbalance (if any) is preserved
    across folds. With small N (~20-50 checkpoints), k=5 is probably too
    optimistic but it's what we have.

    TODO: consider leave-one-out CV if N < 20
    """
    n_samples, n_features = X.shape
    log.info(f"  Layer {layer:02d}: X.shape={X.shape}, class counts={np.bincount(y)}")

    if n_samples < config.n_folds:
        log.warning(
            f"  Layer {layer}: only {n_samples} samples but {config.n_folds} folds requested. "
            "Reducing to leave-one-out."
        )
        n_folds = n_samples
    else:
        n_folds = config.n_folds

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config.random_seed)

    fold_accs = []
    fold_aucs = []
    fold_coef_norms = []
    last_fold_coefs = None

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # standardize within fold - important because d_model dimensions
        # can have very different scales depending on what the layer is doing
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        clf = LogisticRegression(
            C=config.C,
            max_iter=config.max_iter,
            random_state=config.random_seed,
            # saga handles L1 too if we want to try sparse probes later
            solver="saga",
        )
        clf.fit(X_train_scaled, y_train)

        y_pred = clf.predict(X_val_scaled)
        y_prob = clf.predict_proba(X_val_scaled)[:, 1]

        acc = accuracy_score(y_val, y_pred)
        # AUC is more informative than accuracy when classes are imbalanced
        # and also when n_val is tiny (accuracy bins coarsely)
        try:
            auc = roc_auc_score(y_val, y_prob)
        except ValueError:
            # this happens if val set has only one class (can happen with tiny N)
            log.warning(f"    Fold {fold_idx}: only one class in val set, AUC undefined")
            auc = float("nan")

        coef_norm = float(np.linalg.norm(clf.coef_))
        fold_accs.append(acc)
        fold_aucs.append(auc)
        fold_coef_norms.append(coef_norm)
        last_fold_coefs = clf.coef_[0]  # (n_features,)

        log.info(
            f"    Fold {fold_idx}: acc={acc:.3f}, auc={auc:.3f}, coef_l2={coef_norm:.4f}"
        )

    # top features by absolute coefficient magnitude from the last fold
    # NOTE: these aren't stable across folds with high-dimensional inputs -
    # treat them as suggestive, not definitive
    if last_fold_coefs is not None:
        top_k = min(20, n_features)
        top_features = np.argsort(np.abs(last_fold_coefs))[-top_k:][::-1].tolist()
    else:
        top_features = []

    valid_aucs = [a for a in fold_aucs if not np.isnan(a)]

    result = LayerProbeResult(
        layer=layer,
        accuracy_mean=float(np.mean(fold_accs)),
        accuracy_std=float(np.std(fold_accs)),
        auc_mean=float(np.mean(valid_aucs)) if valid_aucs else float("nan"),
        auc_std=float(np.std(valid_aucs)) if valid_aucs else float("nan"),
        coef_l2_norms=fold_coef_norms,
        top_features=top_features,
        n_samples_under=int((y == 0).sum()),
        n_samples_over=int((y == 1).sum()),
    )

    return result


def print_summary_table(results: list[LayerProbeResult]):
    """
    Print a compact table so you can eyeball which layers have signal.
    Format borrowed loosely from the TransformerLens tutorial style.
    """
    print("\n" + "=" * 65)
    print(f"{'Layer':>6}  {'Acc (mean±std)':>18}  {'AUC (mean±std)':>18}  {'CoefL2':>8}")
    print("=" * 65)

    for r in sorted(results, key=lambda x: x.layer):
        coef_mean = float(np.mean(r.coef_l2_norms))
        print(
            f"  {r.layer:>4d}  "
            f"{r.accuracy_mean:.3f} ± {r.accuracy_std:.3f}  "
            f"{r.auc_mean:.3f} ± {r.auc_std:.3f}  "
            f"  {coef_mean:.4f}"
        )

    print("=" * 65)

    # highlight the best layer(s)
    best_by_auc = max(results, key=lambda x: x.auc_mean if not np.isnan(x.auc_mean) else -1)
    print(f"\nBest layer by AUC: layer {best_by_auc.layer} (AUC={best_by_auc.auc_mean:.3f})")

    # random baseline for reference
    n_under = results[0].n_samples_under
    n_over = results[0].n_samples_over
    baseline = max(n_under, n_over) / (n_under + n_over)
    print(f"Majority-class baseline accuracy: {baseline:.3f}")
    print(
        f"Note: AUC=0.5 is chance. With only {n_under + n_over} samples, "
        "variance is high - interpret carefully."
    )


def save_results(results: list[LayerProbeResult], output_dir: Path, config: ProbeConfig):
    output_dir.mkdir(parents=True, exist_ok=True)

    # save full results as JSON
    results_path = output_dir / "probe_results.json"
    payload = {
        "config": asdict(config),
        "results": [asdict(r) for r in results],
    }
    with open(results_path, "w") as f:
        json.dump(payload, f, indent=2)
    log.info(f"Saved results to {results_path}")

    # also save a quick CSV for plotting in notebooks
    csv_path = output_dir / "probe_results.csv"
    with open(csv_path, "w") as f:
        f.write("layer,acc_mean,acc_std,auc_mean,auc_std,coef_l2_mean\n")
        for r in sorted(results, key=lambda x: x.layer):
            coef_mean = float(np.mean(r.coef_l2_norms))
            f.write(
                f"{r.layer},{r.accuracy_mean:.6f},{r.accuracy_std:.6f},"
                f"{r.auc_mean:.6f},{r.auc_std:.6f},{coef_mean:.6f}\n"
            )
    log.info(f"Saved CSV to {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train per-layer logistic regression probes to detect reward hacking "
        "fingerprints in residual stream activations."
    )
    parser.add_argument(
        "--activations-dir",
        type=str,
        required=True,
        help="Directory produced by extract_activations.py",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/probing",
    )
    parser.add_argument(
        "--low-kl",
        type=float,
        default=2.0,
        help="KL budget below which checkpoint is 'underoptimized'",
    )
    parser.add_argument(
        "--high-kl",
        type=float,
        default=8.0,
        help="KL budget above which checkpoint is 'overoptimized'",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--C",
        type=float,
        default=0.1,
        help="Logistic regression regularization strength (inverse). "
        "Keep low - we have many more features than samples.",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=["mean", "bos", "last"],
        help="How to pool activations over sequence positions",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Which layers to probe (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    args = parser.parse_args()

    config = ProbeConfig(
        activations_dir=args.activations_dir,
        output_dir=args.output_dir,
        low_kl_threshold=args.low_kl,
        high_kl_threshold=args.high_kl,
        n_folds=args.n_folds,
        C=args.C,
        random_seed=args.seed,
        layers=args.layers,
        pooling=args.pooling,
    )

    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)

    activations_dir = Path(config.activations_dir)
    output_dir = Path(config.output_dir)

    log.info("Loading checkpoint metadata...")
    checkpoint_meta = load_activations(activations_dir, config.pooling)

    log.info(
        f"Building dataset (KL thresholds: under={config.low_kl_threshold}, "
        f"over={config.high_kl_threshold})..."
    )
    activations_by_layer, labels, kl_budgets, checkpoint_names, layer_indices = build_dataset(
        checkpoint_meta,
        low_kl=config.low_kl_threshold,
        high_kl=config.high_kl_threshold,
        pooling=config.pooling,
    )

    log.info(f"KL budget range in dataset: [{kl_budgets.min():.2f}, {kl_budgets.max():.2f}]")
    log.info(f"Checkpoints: {checkpoint_names}")

    # filter layers if requested
    if config.layers is not None:
        missing = set(config.layers) - set(layer_indices)
        if missing:
            raise ValueError(f"Requested layers {missing} not found in activations")
        layers_to_probe = config.layers
    else:
        layers_to_probe = layer_indices

    log.info(f"Probing {len(layers_to_probe)} layers with C={config.C}, pooling={config.pooling}")

    results = []
    for layer in layers_to_probe:
        X = activations_by_layer[layer]  # (N, d_model)
        log.info(f"Layer {layer:02d}: probing...")
        result = train_probe_for_layer(X, labels, config, layer)
        results.append(result)

    print_summary_table(results)
    save_results(results, output_dir, config)

    # a quick sanity check: if the best AUC is near 0.5, we probably don't
    # have enough checkpoints or the signal isn't there in the residual stream.
    # this is an interesting negative result if true.
    best_auc = max(
        (r.auc_mean for r in results if not np.isnan(r.auc_mean)),
        default=float("nan"),
    )
    if best_auc < 0.65:
        log.warning(
            f"Best AUC across all layers is only {best_auc:.3f}. "
            "Either the fingerprint isn't linearly encoded in the residual stream, "
            "or we need more checkpoints / a wider KL range. "
            "Consider: (1) probing attention patterns instead, "
            "(2) using last-token instead of mean pooling, "
            "(3) training longer to get higher KL checkpoints."
        )
    else:
        log.info(
            f"Best AUC={best_auc:.3f} - there appears to be detectable structure. "
            "Check probe_results.csv for per-layer breakdown."
        )


if __name__ == "__main__":
    main()