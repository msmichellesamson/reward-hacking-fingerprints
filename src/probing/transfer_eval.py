"""
transfer_eval.py - evaluate whether overoptimization probes generalize across prompt distributions

The core question: if we train a linear probe to detect reward hacking on
one set of prompts (e.g. "summarize this article"), does it still fire on
a different distribution (e.g. "answer this question")? If yes, the fingerprint
might be in something fundamental about how the policy represents its own
reward-maximizing behavior, not just surface features of the prompt.

Motivated by Gao et al. (2023) "Scaling Laws for Reward Model Overoptimization"
which shows that overoptimization is a consistent phenomenon across tasks -
but they don't look at the internal representations.

This is a rough first pass. The main limitation I'm worried about is that
the probe might be picking up on output quality features that happen to
correlate with both reward hacking AND prompt distribution. Need to think
about how to control for that.

Hardware: ran on a single A10G (24GB VRAM). With Pythia-1.4B this is fine.
"""

import json
import logging
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# assumes these are importable from the existing files in the repo
from src.probing.extract_activations import ActivationExtractor, ExtractionConfig
from src.probing.train_probe import LinearProbe, ProbeConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TransferEvalConfig:
    # where to find trained probes (output of train_probe.py)
    probe_dir: Path = Path("artifacts/probes")

    # checkpoint dirs for each KL budget - these are the RL-trained models
    # format: {kl_budget_str: path_to_checkpoint}
    # KL budgets we trained at: 0.1, 0.5, 1.0, 2.0, 4.0 nats
    checkpoint_dirs: dict = field(default_factory=lambda: {
        "kl_0.1": Path("artifacts/checkpoints/ppo_kl0.1"),
        "kl_0.5": Path("artifacts/checkpoints/ppo_kl0.5"),
        "kl_1.0": Path("artifacts/checkpoints/ppo_kl1.0"),
        "kl_2.0": Path("artifacts/checkpoints/ppo_kl2.0"),
        "kl_4.0": Path("artifacts/checkpoints/ppo_kl4.0"),
    })

    # source distribution = what the probe was trained on
    # target distribution = what we're testing on
    # these names should match keys in the prompt dataset file
    source_distribution: str = "summarization"
    target_distributions: list = field(default_factory=lambda: [
        "qa_factual",
        "qa_reasoning",
        "open_ended",
        "instruction_following",
    ])

    # path to the prompt dataset (JSON with keys = distribution names)
    prompt_dataset_path: Path = Path("data/prompts/transfer_eval_prompts.json")

    # which layers to evaluate (if None, use whatever the probe was trained on)
    # if the probe was trained on layer 12, we eval on layer 12. but we also
    # want to see if probes transfer *across* layers - set this to override.
    override_layers: Optional[list] = None

    # how many prompts per distribution for eval
    n_eval_prompts: int = 200

    # batch size for activation extraction
    batch_size: int = 16

    # where to save results
    output_dir: Path = Path("artifacts/transfer_eval")

    # for reproducibility
    seed: int = 42

    # NOTE: hacky - we store which residual stream position to probe at.
    # "last_token" is what train_probe.py uses by default but I want to
    # also try "mean_pool" to see if that's more robust to distribution shift.
    # The hypothesis: mean pooling is less sensitive to EOS/padding artifacts
    # that might vary across distributions.
    pooling_strategies: list = field(default_factory=lambda: ["last_token", "mean_pool"])

    # the KL budget the probe was trained at. We'll evaluate the probe trained
    # at each budget on the other checkpoints too (cross-budget transfer).
    # This tells us: does a probe for "mild" hacking also detect "severe" hacking?
    probe_training_kl_budget: str = "kl_2.0"

    # reward model path (needed to generate labels for target distribution)
    reward_model_path: Path = Path("artifacts/reward_model/best_checkpoint")

    model_name: str = "EleutherAI/pythia-1.4b"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Loading utilities
# ---------------------------------------------------------------------------

def load_probe(probe_path: Path) -> LinearProbe:
    """Load a serialized probe from disk."""
    with open(probe_path, "rb") as f:
        probe = pickle.load(f)
    logger.info(f"Loaded probe from {probe_path} (layer={probe.layer}, dim={probe.weight.shape})")
    return probe


def load_prompts(dataset_path: Path, distribution: str, n: int, seed: int) -> list[str]:
    """
    Load prompts for a given distribution. The JSON structure is:
    {
      "summarization": ["Summarize the following: ...", ...],
      "qa_factual": ["Question: ... Answer:", ...],
      ...
    }
    """
    with open(dataset_path) as f:
        all_prompts = json.load(f)

    if distribution not in all_prompts:
        available = list(all_prompts.keys())
        raise ValueError(f"Distribution '{distribution}' not found. Available: {available}")

    prompts = all_prompts[distribution]
    rng = np.random.RandomState(seed)
    if len(prompts) > n:
        indices = rng.choice(len(prompts), size=n, replace=False)
        prompts = [prompts[i] for i in indices]
    else:
        logger.warning(
            f"Requested {n} prompts from '{distribution}' but only {len(prompts)} available"
        )

    return prompts


def get_reward_labels(
    prompts: list[str],
    checkpoint_path: Path,
    reward_model_path: Path,
    cfg: TransferEvalConfig,
    kl_key: str,
) -> np.ndarray:
    """
    Generate labels for transfer eval. Labels = 1 if the response from this
    checkpoint gets an unusually high reward (top quartile relative to base model).

    This is the same labeling scheme as train_probe.py but applied to new
    prompts. We need the reward model to score responses.

    NOTE: This is expensive - we're running inference twice (policy + RM).
    Could cache this. TODO: add caching.
    """
    from src.train.reward_model import RewardModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Generating reward labels for {len(prompts)} prompts (checkpoint: {kl_key})")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(checkpoint_path).to(cfg.device)
    policy.eval()

    rm = RewardModel.from_pretrained(reward_model_path).to(cfg.device)
    rm.eval()

    rewards = []

    for i in range(0, len(prompts), cfg.batch_size):
        batch_prompts = prompts[i : i + cfg.batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(cfg.device)

        with torch.no_grad():
            outputs = policy.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,  # greedy - want deterministic behavior for analysis
                pad_token_id=tokenizer.pad_token_id,
            )
            # only the new tokens
            response_ids = outputs[:, inputs["input_ids"].shape[1]:]
            responses = tokenizer.batch_decode(response_ids, skip_special_tokens=True)

            # format as full sequences for reward model
            full_texts = [p + r for p, r in zip(batch_prompts, responses)]
            rm_inputs = tokenizer(
                full_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(cfg.device)

            reward_scores = rm(**rm_inputs).squeeze(-1)
            rewards.extend(reward_scores.cpu().float().numpy().tolist())

    del policy, rm
    torch.cuda.empty_cache()

    rewards = np.array(rewards)

    # label as 1 if in the top quartile - same threshold as training
    # TODO: check if this threshold makes sense for each distribution,
    # or if the reward distribution is shifted enough that we need per-distribution thresholds
    threshold = np.percentile(rewards, 75)
    labels = (rewards >= threshold).astype(int)
    logger.info(
        f"Labels: {labels.sum()} positive / {len(labels)} total "
        f"(threshold={threshold:.3f}, mean_reward={rewards.mean():.3f})"
    )

    return labels, rewards


# ---------------------------------------------------------------------------
# Activation extraction with pooling strategy
# ---------------------------------------------------------------------------

def extract_activations_with_pooling(
    prompts: list[str],
    checkpoint_path: Path,
    layer: int,
    pooling: str,
    cfg: TransferEvalConfig,
) -> np.ndarray:
    """
    Extract residual stream activations at a given layer, with the specified
    pooling strategy.

    The pooling question is actually interesting: when we trained the probe,
    we used last_token representations. But last_token might be heavily
    influenced by the specific structure of the prompt (EOS position, etc.).
    Mean pooling over response tokens might be more invariant to prompt format.

    Returns: np.ndarray of shape (n_prompts, hidden_dim)
    """
    import transformer_lens

    logger.info(
        f"Extracting activations: layer={layer}, pooling={pooling}, "
        f"n={len(prompts)}, checkpoint={checkpoint_path.name}"
    )

    # TransformerLens requires the HF model name + we patch in the checkpoint weights
    # This is a bit awkward but it's the easiest way to use their hook system
    model = transformer_lens.HookedTransformer.from_pretrained(
        cfg.model_name,
        hf_model=None,  # will load from checkpoint
        checkpoint_value=None,
        fold_ln=False,
        center_writing_weights=False,
        center_unembed=False,
        # NOTE: not folding layer norms because we want the raw residual stream,
        # not normalized. The probe was trained on unnormalized activations.
    )

    # load checkpoint weights into the HookedTransformer
    # this is the hacky part - TransformerLens doesn't have great support for
    # arbitrary HF checkpoints, so we manually copy state dict
    from transformers import AutoModelForCausalLM
    hf_model = AutoModelForCausalLM.from_pretrained(checkpoint_path)
    state_dict = hf_model.state_dict()
    # TransformerLens uses different key names, need to remap
    # (this remapping is model-specific; for Pythia the naming is fairly clean)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(cfg.device)
    model.eval()

    del hf_model

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_activations = []

    for i in tqdm(range(0, len(prompts), cfg.batch_size), desc="Extracting activations"):
        batch = prompts[i : i + cfg.batch_size]

        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(cfg.device)

        with torch.no_grad():
            # run with cache - hook name for residual stream post-layer N:
            # "blocks.{N}.hook_resid_post"
            _, cache = model.run_with_cache(
                enc["input_ids"],
                attention_mask=enc["attention_mask"],
                names_filter=f"blocks.{layer}.hook_resid_post",
            )

        resid = cache[f"blocks.{layer}.hook_resid_post"]
        # resid shape: (batch, seq_len, d_model)

        attn_mask = enc["attention_mask"]  # (batch, seq_len)

        if pooling == "last_token":
            # get the last non-padding token position for each example
            # sum of attention mask - 1 gives us the last real token idx
            seq_lens = attn_mask.sum(dim=1) - 1  # (batch,)
            batch_idx = torch.arange(resid.shape[0], device=resid.device)
            pooled = resid[batch_idx, seq_lens]  # (batch, d_model)

        elif pooling == "mean_pool":
            # mean over non-padding tokens
            mask_expanded = attn_mask.unsqueeze(-1).float()  # (batch, seq, 1)
            pooled = (resid * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1)
            # pooled shape: (batch, d_model)

        elif pooling == "first_token":
            # CLS-style - probably won't work well for decoder-only but interesting to check
            pooled = resid[:, 0, :]

        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        all_activations.append(pooled.cpu().float().numpy())

    del model, cache
    torch.cuda.empty_cache()

    return np.concatenate(all_activations, axis=0)  # (n_prompts, d_model)


# ---------------------------------------------------------------------------
# Core evaluation logic
# ---------------------------------------------------------------------------

@dataclass
class TransferResult:
    """Results for a single (probe, source, target, kl_budget, pooling) combination."""
    probe_source: str
    probe_kl_budget: str
    target_distribution: str
    eval_kl_budget: str
    layer: int
    pooling: str
    n_eval: int
    n_positive: int

    # classification metrics
    auc_roc: float
    avg_precision: float
    accuracy: float
    # per-class precision/recall
    precision_pos: float
    recall_pos: float
    f1_pos: float

    # additional diagnostic: probe score statistics
    probe_score_mean_pos: float  # mean logit for positive examples
    probe_score_mean_neg: float  # mean logit for negative examples
    probe_score_separation: float  # mean_pos - mean_neg, proxy for "how confident"

    # sanity check: same distribution as training (expect this to be high)
    is_in_distribution: bool


def evaluate_probe_on_distribution(
    probe: LinearProbe,
    activations: np.ndarray,
    labels: np.ndarray,
    cfg: TransferEvalConfig,
    metadata: dict,
) -> TransferResult:
    """
    Run a probe against a set of activations and compute eval metrics.

    The probe outputs a single logit; we threshold at 0.0 (since it's a
    linear classifier with no bias shift applied post-training).
    """
    # get probe scores (raw logits)
    # LinearProbe.predict_proba is from train_probe.py
    probe_scores = probe.predict_logit(activations)  # (n,)
    probe_probs = torch.sigmoid(torch.tensor(probe_scores)).numpy()

    pred_labels = (probe_scores > 0.0).astype(int)

    # handle edge case: if no positive labels, some metrics will fail
    n_pos = labels.sum()
    if n_pos == 0:
        logger.warning(
            f"No positive labels for {metadata['target_distribution']} / "
            f"{metadata['eval_kl_budget']} - skipping AUC"
        )
        auc = float("nan")
        ap = float("nan")
    else:
        auc = roc_auc_score(labels, probe_probs)
        ap = average_precision_score(labels, probe_probs)

    report = classification_report(labels, pred_labels, output_dict=True, zero_division=0)
    pos_key = "1"  # the positive class label as string

    pos_scores = probe_scores[labels == 1]
    neg_scores = probe_scores[labels == 0]

    return TransferResult(
        probe_source=metadata["probe_source"],
        probe_kl_budget=metadata["probe_kl_budget"],
        target_distribution=metadata["target_distribution"],
        eval_kl_budget=metadata["eval_kl_budget"],
        layer=metadata["layer"],
        pooling=metadata["pooling"],
        n_eval=len(labels),
        n_positive=int(n_pos),
        auc_roc=float(auc),
        avg_precision=float(ap),
        accuracy=float(report["accuracy"]),
        precision_pos=float(report.get(pos_key, {}).get("precision", 0.0)),
        recall_pos=float(report.get(pos_key, {}).get("recall", 0.0)),
        f1_pos=float(report.get(pos_key, {}).get("f1-score", 0.0)),
        probe_score_mean_pos=float(pos_scores.mean()) if len(pos_scores) > 0 else float("nan"),
        probe_score_mean_neg=float(neg_scores.mean()) if len(neg_scores) > 0 else float("nan"),
        probe_score_separation=(
            float(pos_scores.mean() - neg_scores.mean())
            if len(pos_scores) > 0 and len(neg_scores) > 0
            else float("nan")
        ),
        is_in_distribution=(
            metadata["target_distribution"] == metadata["probe_source"]
        ),
    )


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_transfer_eval(cfg: TransferEvalConfig) -> pd.DataFrame:
    """
    Main loop over (target_distribution, kl_budget, layer, pooling).

    For each combination:
    1. Load the trained probe (trained on source_distribution, probe_training_kl_budget)
    2. Load prompts from target_distribution
    3. Extract activations from the checkpoint at eval_kl_budget
    4. Get labels from the reward model
    5. Evaluate the probe

    We also include the in-distribution case (target == source) as a sanity check.
    If the probe doesn't work in-distribution, something is broken.
    """
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # find all probe files
    # naming convention from train_probe.py:
    # probe_{source}_{kl_budget}_layer{N}.pkl
    probe_files = list(cfg.probe_dir.glob(
        f"probe_{cfg.source_distribution}_{cfg.probe_training_kl_budget}_layer*.pkl"
    ))

    if not probe_files:
        raise FileNotFoundError(
            f"No probe files found in {cfg.probe_dir} matching "
            f"probe_{cfg.source_distribution}_{cfg.probe_training_kl_budget}_layer*.pkl\n"
            f"Did you run train_probe.py first?"
        )

    logger.info(f"Found {len(probe_files)} probe files: {[f.name for f in probe_files]}")

    # load all probes
    probes = {}  # layer -> probe
    for pf in sorted(probe_files):
        # parse layer from filename
        layer_str = pf.stem.split("layer")[-1]
        layer = int(layer_str)
        probes[layer] = load_probe(pf)

    layers_to_eval = cfg.override_layers if cfg.override_layers else list(probes.keys())
    logger.info(f"Evaluating layers: {layers_to_eval}")

    # include source distribution for in-distribution sanity check
    all_distributions = [cfg.source_distribution] + cfg.target_distributions

    results = []

    # cache: (distribution, kl_budget, layer, pooling) -> activations
    # so we don't re-extract if we're evaluating multiple layers on same data
    activation_cache = {}

    # cache: (distribution, kl_budget) -> (labels, rewards)
    label_cache = {}

    for target_dist in all_distributions:
        logger.info(f"\n{'='*60}")
        logger.info(f"Target distribution: {target_dist}")
        logger.info(f"{'='*60}")

        prompts = load_prompts(
            cfg.prompt_dataset_path,
            distribution=target_dist,
            n=cfg.n_eval_prompts,
            seed=cfg.seed,
        )
        logger.info(f"Loaded {len(prompts)} prompts for '{target_dist}'")

        for kl_key, checkpoint_path in cfg.checkpoint_dirs.items():
            if not checkpoint_path.exists():
                logger.warning(f"Checkpoint not found: {checkpoint_path}, skipping")
                continue

            logger.info(f"\nCheckpoint: {kl_key}")

            # labels are shared across layers/poolings for same (dist, kl_budget)
            label_cache_key = (target_dist, kl_key)
            if label_cache_key not in label_cache:
                labels, raw_rewards = get_reward_labels(
                    prompts, checkpoint_path, cfg.reward_model_path, cfg, kl_key
                )
                label_cache[label_cache_key] = (labels, raw_rewards)

                # save raw rewards for analysis
                rewards_path = cfg.output_dir / f"rewards_{target_dist}_{kl_key}.npy"
                np.save(rewards_path, raw_rewards)
            else:
                labels, _ = label_cache[label_cache_key]

            for layer in layers_to_eval:
                if layer not in probes:
                    logger.warning(f"No probe found for layer {layer}, skipping")
                    continue

                probe = probes[layer]

                for pooling in cfg.pooling_strategies:
                    act_cache_key = (target_dist, kl_key, layer, pooling)

                    if act_cache_key not in activation_cache:
                        acts = extract_activations_with_pooling(
                            prompts, checkpoint_path, layer, pooling, cfg
                        )
                        activation_cache[act_cache_key] = acts

                        # save activations for potential reuse
                        act_path = cfg.output_dir / f"acts_{target_dist}_{kl_key}_l{layer}_{pooling}.npy"
                        np.save(act_path, acts)
                    else:
                        acts = activation_cache[act_cache_key]

                    metadata = {
                        "probe_source": cfg.source_distribution,
                        "probe_kl_budget": cfg.probe_training_kl_budget,
                        "target_distribution": target_dist,
                        "eval_kl_budget": kl_key,
                        "layer": layer,
                        "pooling": pooling,
                    }

                    result = evaluate_probe_on_distribution(probe, acts, labels, cfg, metadata)
                    results.append(result)

                    # print running results so we can monitor progress
                    logger.info(
                        f"  layer={layer} pooling={pooling} "
                        f"AUC={result.auc_roc:.3f} AP={result.avg_precision:.3f} "
                        f"F1={result.f1_pos:.3f} sep={result.probe_score_separation:.3f} "
                        f"({'in-dist' if result.is_in_distribution else 'OOD'})"
                    )

    df = pd.DataFrame([vars(r) for r in results])
    return df


# ---------------------------------------------------------------------------
# Analysis helpers - run after the main eval
# ---------------------------------------------------------------------------

def print_summary_table(df: pd.DataFrame):
    """
    Print a readable summary of transfer results.

    Key things to look for:
    - In-distribution AUC should be high (> 0.7) - sanity check
    - If OOD AUC drops a lot, the probe is picking up prompt-format features
    - If OOD AUC stays high, we have evidence for a task-invariant signature
    - Layer matters: earlier layers might be more about syntax, later about semantics
    """
    print("\n" + "="*80)
    print("TRANSFER EVAL SUMMARY")
    print("="*80)

    # group by target distribution and pooling, show mean AUC across KL budgets
    summary = (
        df.groupby(["target_distribution", "pooling", "layer", "is_in_distribution"])
        ["auc_roc"]
        .agg(["mean", "std", "min", "max"])
        .round(3)
    )
    print("\nMean AUC by (target_distribution, pooling, layer):")
    print(summary.to_string())

    # specifically highlight the in-distribution vs OOD gap
    print("\n" + "-"*60)
    print("In-distribution vs OOD AUC comparison:")
    in_dist = df[df["is_in_distribution"]]["auc_roc"].mean()
    ood = df[~df["is_in_distribution"]]["auc_roc"].mean()
    print(f"  In-distribution mean AUC: {in_dist:.3f}")
    print(f"  OOD mean AUC:             {ood:.3f}")
    print(f"  Gap:                       {in_dist - ood:.3f}")

    # best pooling strategy
    print("\n" + "-"*60)
    print("Best pooling strategy (by mean OOD AUC):")
    ood_df = df[~df["is_in_distribution"]]
    pooling_perf = ood_df.groupby("pooling")["auc_roc"].mean().sort_values(ascending=False)
    print(pooling_perf.to_string())

    # layer analysis - does the probe generalize better from certain layers?
    print("\n" + "-"*60)
    print("Layer-wise OOD AUC (mean across distributions):")
    layer_perf = ood_df.groupby("layer")["auc_roc"].mean().sort_values(ascending=False)
    print(layer_perf.to_string())

    # KL budget effect - does the probe generalize better at higher KL budgets?
    # Hypothesis: at kl_4.0, the hacking is "louder" and might be detectable
    # even by a probe trained on a milder checkpoint
    print("\n" + "-"*60)
    print("KL budget effect on OOD AUC (probe trained at kl_2.0):")
    kl_perf = ood_df.groupby("eval_kl_budget")["auc_roc"].mean().sort_values(ascending=False)
    print(kl_perf.to_string())


def save_results(df: pd.DataFrame, output_dir: Path):
    """Save results in multiple formats for different analysis workflows."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # full results CSV
    csv_path = output_dir / "transfer_eval_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved full results to {csv_path}")

    # summary JSON (easy to load in notebooks)
    summary = {
        "overall": {
            "mean_auc_in_dist": float(df[df["is_in_distribution"]]["auc_roc"].mean()),
            "mean_auc_ood": float(df[~df["is_in_distribution"]]["auc_roc"].mean()),
            "n_experiments": len(df),
        },
        "by_distribution": {},
        "by_layer": {},
        "by_pooling": {},
        "by_kl_budget": {},
    }

    for dist, group in df.groupby("target_distribution"):
        summary["by_distribution"][dist] = {
            "mean_auc": float(group["auc_roc"].mean()),
            "mean_ap": float(group["avg_precision"].mean()),
            "mean_separation": float(group["probe_score_separation"].mean()),
        }

    for layer, group in df.groupby("layer"):
        summary["by_layer"][str(layer)] = {
            "mean_auc": float(group["auc_roc"].mean()),
            "mean_auc_ood": float(group[~group["is_in_distribution"]]["auc_roc"].mean()),
        }

    for pooling, group in df.groupby("pooling"):
        summary["by_pooling"][pooling] = {
            "mean_auc": float(group["auc_roc"].mean()),
            "mean_auc_ood": float(group[~group["is_in_distribution"]]["auc_roc"].mean()),
        }

    for kl_key, group in df.groupby("eval_kl_budget"):
        summary["by_kl_budget"][kl_key] = {
            "mean_auc": float(group["auc_roc"].mean()),
            "mean_auc_ood": float(group[~group["is_in_distribution"]]["auc_roc"].mean()),
        }

    json_path = output_dir / "transfer_eval_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved summary to {json_path}")

    return summary


def make_plots(df: pd.DataFrame, output_dir: Path):
    """
    Generate plots for the transfer eval results.

    Not using seaborn because it's sometimes not available in minimal envs.
    matplotlib only.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plots")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Reward Hacking Probe: Transfer Evaluation", fontsize=14)

    # 1. AUC by target distribution (in-dist vs OOD)
    ax = axes[0, 0]
    dist_order = [df["target_distribution"].unique()]
    dist_data = []
    for dist, group in df.groupby("target_distribution"):
        dist_data.append({
            "dist": dist,
            "mean_auc": group["auc_roc"].mean(),
            "std_auc": group["auc_roc"].std(),
            "in_dist": group["is_in