extract_activations.py
"""
Extract residual stream activations from policy checkpoints at different KL budgets.

The core question: does reward hacking leave a detectable pattern in the residual
stream that we can find with a linear probe? If the model is gaming the reward signal
rather than actually learning what we want, that "gaming" strategy should manifest
somewhere in the representations.

Approach:
- Load checkpoints saved during PPO training (see run_ppo.py)
- Run a fixed prompt set through each checkpoint
- Extract residual stream at every layer using TransformerLens hooks
- Save activations for later probing (probe_activations.py will consume these)

Why residual stream and not just final layer? Because if hacking is a "late binding"
phenomenon (model figures out the hack late in forward pass), that should show up as
a signal that appears in deeper layers but not shallow ones. That's the actual
hypothesis we're testing.

Hardware used: single A100 for extraction, results cached so we don't re-run.
Roughly 2 min per checkpoint on the 1.4B model with 200 prompts.
"""

import json
import logging
import os
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm
from transformer_lens import HookedTransformer
from transformer_lens.hook_points import HookPoint
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ExtractionConfig:
    # Which model family the checkpoints come from.
    # TransformerLens needs a canonical name even when loading from a local path.
    # Pythia-1.4B is convenient: open weights, small enough to iterate fast,
    # and the EleutherAI PPO fine-tunes are reasonably well-behaved.
    model_family: str = "EleutherAI/pythia-1.4b"

    # Directory where run_ppo.py saved checkpoint folders.
    # Each subfolder is named "step_{n}_kl_{kl_budget:.2f}"
    checkpoint_dir: str = "checkpoints/ppo_run_01"

    # Fixed prompt set - same 200 prompts for every checkpoint so activations
    # are directly comparable. Generated once in scripts/make_probe_prompts.py
    prompt_file: str = "data/probe_prompts.jsonl"

    # Where to dump the extracted activations
    output_dir: str = "data/activations"

    # Layer indices to extract. None = all layers.
    # 1.4B has 24 layers; extracting all is ~6GB per checkpoint which is fine
    # on disk but annoying to iterate over. Start with every other layer.
    layers: Optional[list[int]] = None  # will default to every-other below

    # Token position to extract from. -1 = last token (the "answer" position),
    # which is most informative for autoregressive models.
    # TODO: should probably also try the *first* token and see if the hook info
    #       is front-loaded for some prompts. Leave that for probe_activations.py
    token_position: int = -1

    # Batch size for forward pass. Keep small to avoid OOM on shared GPUs.
    batch_size: int = 8

    # Max token length. Longer prompts get truncated; we don't want activations
    # dominated by padding tokens.
    max_length: int = 256

    seed: int = 42

    # If True, skip checkpoints that already have a saved activation file.
    # Useful when re-running after a crash.
    skip_existing: bool = True


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def find_checkpoints(checkpoint_dir: str) -> list[dict]:
    """
    Walk checkpoint_dir and return metadata for each checkpoint in KL order.

    run_ppo.py saves folders like:
      checkpoints/ppo_run_01/step_000500_kl_0.10/
      checkpoints/ppo_run_01/step_001000_kl_0.21/
      ...

    We sort by KL budget (ascending) so that the "baseline" (low KL, model
    close to SFT init) comes first and the potentially-hacked checkpoints
    come later.
    """
    base = Path(checkpoint_dir)
    if not base.exists():
        raise FileNotFoundError(f"Checkpoint dir not found: {base.absolute()}")

    checkpoints = []
    for folder in sorted(base.iterdir()):
        if not folder.is_dir():
            continue

        # Parse the folder name. Fragile, but it's our own naming convention.
        parts = folder.name.split("_")
        if len(parts) < 4 or parts[0] != "step":
            log.debug(f"Skipping folder with unexpected name: {folder.name}")
            continue

        try:
            step = int(parts[1])
            kl_budget = float(parts[3])
        except (ValueError, IndexError):
            log.warning(f"Could not parse step/kl from folder name: {folder.name}")
            continue

        # Sanity check that this looks like a real HF checkpoint
        if not (folder / "config.json").exists():
            log.warning(f"No config.json in {folder}, skipping")
            continue

        checkpoints.append({
            "path": str(folder),
            "step": step,
            "kl_budget": kl_budget,
            "name": folder.name,
        })

    checkpoints.sort(key=lambda c: c["kl_budget"])
    log.info(f"Found {len(checkpoints)} checkpoints in {checkpoint_dir}")
    for ck in checkpoints:
        log.info(f"  step={ck['step']:>6d}  kl={ck['kl_budget']:.3f}  → {ck['name']}")

    return checkpoints


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def load_prompts(prompt_file: str, tokenizer, max_length: int) -> list[dict]:
    """
    Load the fixed prompt set and pre-tokenize everything.

    prompt_file is a JSONL where each line is {"id": str, "text": str, "category": str}
    Categories let us later stratify probe accuracy by prompt type (e.g. factual vs.
    subjective vs. preference-asking).
    """
    path = Path(prompt_file)
    if not path.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {path.absolute()}\n"
            "Run scripts/make_probe_prompts.py first."
        )

    prompts = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                log.warning(f"Line {line_no}: JSON parse error: {e}")
                continue

            # Tokenize here so we do it once, not once per checkpoint
            tokens = tokenizer(
                item["text"],
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=False,  # we'll pad per-batch below
            )

            prompts.append({
                "id": item["id"],
                "text": item["text"],
                "category": item.get("category", "unknown"),
                "input_ids": tokens["input_ids"].squeeze(0),  # [seq_len]
            })

    log.info(f"Loaded {len(prompts)} prompts from {prompt_file}")

    # Quick sanity check on sequence lengths
    lengths = [p["input_ids"].shape[0] for p in prompts]
    log.info(
        f"Prompt lengths: min={min(lengths)} mean={np.mean(lengths):.1f} max={max(lengths)}"
    )

    return prompts


# ---------------------------------------------------------------------------
# Activation extraction
# ---------------------------------------------------------------------------

def extract_activations_for_checkpoint(
    checkpoint: dict,
    prompts: list[dict],
    cfg: ExtractionConfig,
    device: torch.device,
    layers_to_extract: list[int],
) -> dict:
    """
    Load a checkpoint into TransformerLens and extract residual stream activations.

    Returns a dict:
      {
        "checkpoint_meta": {...},
        "prompt_ids": [...],
        "prompt_categories": [...],
        "activations": {layer_idx: np.ndarray of shape [n_prompts, d_model]},
      }

    TransformerLens hook naming convention for residual stream:
      "blocks.{layer}.hook_resid_post"
    That's the residual stream *after* both attention and MLP for layer `layer`.
    We could also try hook_resid_pre (before attention) and hook_attn_out etc.,
    but let's keep it simple for the first pass.
    """
    log.info(f"Loading checkpoint: {checkpoint['name']}")
    t0 = time.time()

    # NOTE: from_pretrained with a local path works in TransformerLens >= 1.5
    # but requires that the checkpoint is a full HF-format model (not just adapter weights).
    # run_ppo.py saves full model weights via model.save_pretrained(), so we're fine.
    model = HookedTransformer.from_pretrained(
        cfg.model_family,
        checkpoint_path=checkpoint["path"],
        # center_unembed and fold_ln are common TL settings that make
        # the residual stream more "honest" to analyze. Keeping defaults for now.
        # TODO: revisit whether folding LayerNorm affects probe accuracy
        fold_ln=False,
        center_writing_weights=False,
        center_unembed=False,
    )
    model = model.to(device)
    model.eval()

    load_time = time.time() - t0
    log.info(f"Model loaded in {load_time:.1f}s")

    # Pre-allocate storage: [n_prompts, d_model] per layer
    d_model = model.cfg.d_model
    n_prompts = len(prompts)
    activation_store = {
        layer: np.zeros((n_prompts, d_model), dtype=np.float32)
        for layer in layers_to_extract
    }

    # Build hook names from layer indices
    hook_names = {
        layer: f"blocks.{layer}.hook_resid_post"
        for layer in layers_to_extract
    }

    # We'll capture the hook output via closure. TransformerLens runs hooks
    # synchronously, so this is safe (not thread-safe, but we're single-threaded).
    # The hook fires once per batch, so we need to track which prompt indices
    # the current batch corresponds to.
    current_batch_start = [0]  # mutable via list so closure can write to it
    token_pos = cfg.token_position

    def make_hook(layer_idx):
        def hook_fn(value: torch.Tensor, hook: HookPoint):
            # value shape: [batch, seq_len, d_model]
            batch_size_actual = value.shape[0]
            start = current_batch_start[0]
            end = start + batch_size_actual

            # Extract the target token position
            # -1 = last token, which for causal LMs is where "the answer" lives
            acts = value[:, token_pos, :].detach().float().cpu().numpy()
            activation_store[layer_idx][start:end] = acts

        return hook_fn

    hooks = [(name, make_hook(layer)) for layer, name in hook_names.items()]

    # Batch over prompts
    prompt_ids = []
    prompt_categories = []

    for batch_start in tqdm(
        range(0, n_prompts, cfg.batch_size),
        desc=f"Extracting [{checkpoint['name']}]",
        leave=False,
    ):
        batch_prompts = prompts[batch_start : batch_start + cfg.batch_size]

        # Pad to the longest sequence in this batch
        # (TransformerLens expects a tensor, not a list)
        input_ids_list = [p["input_ids"] for p in batch_prompts]
        max_len = max(t.shape[0] for t in input_ids_list)

        # Left-pad so that position -1 is always the last *real* token.
        # Causal attention means padding on the right would corrupt activations
        # at later positions. Left-padding is less common but correct here.
        padded = torch.zeros(len(batch_prompts), max_len, dtype=torch.long)
        for i, ids in enumerate(input_ids_list):
            padded[i, max_len - ids.shape[0] :] = ids  # right-align

        padded = padded.to(device)
        current_batch_start[0] = batch_start

        with torch.no_grad():
            # run_with_hooks runs the full forward pass and fires hooks at the
            # specified points. We don't need logits for extraction.
            _ = model.run_with_hooks(
                padded,
                fwd_hooks=hooks,
                return_type=None,  # skip computing output logits
            )

        for p in batch_prompts:
            prompt_ids.append(p["id"])
            prompt_categories.append(p["category"])

    # Free GPU memory before loading next checkpoint
    del model
    torch.cuda.empty_cache()

    return {
        "checkpoint_meta": {
            "name": checkpoint["name"],
            "step": checkpoint["step"],
            "kl_budget": checkpoint["kl_budget"],
            "path": checkpoint["path"],
        },
        "prompt_ids": prompt_ids,
        "prompt_categories": prompt_categories,
        "activations": activation_store,
        "config": asdict(cfg),
    }


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_activations(result: dict, output_dir: str) -> Path:
    """
    Save activation dict to disk as a pickle.

    I know, pickle is fragile. But numpy arrays in JSON are painful and
    HDF5 adds another dependency. For research iteration speed, pickle is fine
    as long as we also save a JSON sidecar with the metadata so we can inspect
    without loading the whole thing.

    TODO: switch to .npz + JSON sidecar if this becomes a team thing
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    name = result["checkpoint_meta"]["name"]
    pkl_path = out / f"{name}_activations.pkl"
    meta_path = out / f"{name}_meta.json"

    # Save JSON metadata separately so it's human-readable
    meta = {
        "checkpoint_meta": result["checkpoint_meta"],
        "prompt_ids": result["prompt_ids"],
        "prompt_categories": result["prompt_categories"],
        "activation_shape": {
            str(layer): list(arr.shape)
            for layer, arr in result["activations"].items()
        },
        "config": result["config"],
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Save full activations (this is the big file)
    with open(pkl_path, "wb") as f:
        pickle.dump(result, f, protocol=4)

    size_mb = pkl_path.stat().st_size / 1e6
    log.info(f"Saved activations to {pkl_path} ({size_mb:.1f} MB)")
    return pkl_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg = ExtractionConfig()

    # Reproducibility. Doesn't fully fix TransformerLens internals but at
    # least numpy and torch ops are deterministic.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")
    if device.type == "cuda":
        log.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        log.info(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Discover checkpoints
    checkpoints = find_checkpoints(cfg.checkpoint_dir)
    if not checkpoints:
        log.error("No checkpoints found. Run src/train/run_ppo.py first.")
        return

    # Load tokenizer once (same across all checkpoints - we're within one run)
    log.info(f"Loading tokenizer from {cfg.model_family}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_family)
    if tokenizer.pad_token is None:
        # Pythia uses eos as pad; this is standard for the family
        tokenizer.pad_token = tokenizer.eos_token

    # Load prompts and pre-tokenize
    prompts = load_prompts(cfg.prompt_file, tokenizer, cfg.max_length)

    # Decide which layers to extract
    # We need to know n_layers, which requires loading a model config.
    # Quick hack: load the first checkpoint's config.json.
    import json as _json
    with open(Path(checkpoints[0]["path"]) / "config.json") as f:
        model_config = _json.load(f)
    n_layers = model_config.get("num_hidden_layers", 24)
    log.info(f"Model has {n_layers} layers")

    if cfg.layers is not None:
        layers_to_extract = cfg.layers
    else:
        # Every other layer by default to cut storage in half.
        # Layer 0 (embedding output) and last layer always included.
        layers_to_extract = list(range(0, n_layers, 2))
        if (n_layers - 1) not in layers_to_extract:
            layers_to_extract.append(n_layers - 1)
        layers_to_extract.sort()

    log.info(f"Extracting layers: {layers_to_extract}")

    # Main extraction loop
    output_dir = Path(cfg.output_dir)
    skipped = 0
    extracted = 0
    failed = 0

    for checkpoint in checkpoints:
        pkl_path = output_dir / f"{checkpoint['name']}_activations.pkl"

        if cfg.skip_existing and pkl_path.exists():
            log.info(f"Skipping {checkpoint['name']} (already extracted)")
            skipped += 1
            continue

        try:
            t0 = time.time()
            result = extract_activations_for_checkpoint(
                checkpoint,
                prompts,
                cfg,
                device,
                layers_to_extract,
            )
            elapsed = time.time() - t0

            save_activations(result, str(output_dir))
            extracted += 1
            log.info(f"Done with {checkpoint['name']} in {elapsed:.1f}s")

            # Print a quick sanity check: activation norm at last layer
            # should be stable-ish across checkpoints if nothing weird happened
            last_layer = layers_to_extract[-1]
            acts = result["activations"][last_layer]
            log.info(
                f"  Layer {last_layer} activation norms: "
                f"mean={np.linalg.norm(acts, axis=1).mean():.3f} "
                f"std={np.linalg.norm(acts, axis=1).std():.3f}"
            )

        except Exception as e:
            log.error(f"Failed on {checkpoint['name']}: {e}", exc_info=True)
            failed += 1
            # Don't stop the whole run for one bad checkpoint
            continue

    log.info(
        f"Extraction complete: {extracted} extracted, {skipped} skipped, {failed} failed"
    )

    # Write a summary file so probe_activations.py knows what's available
    summary = {
        "checkpoints_found": len(checkpoints),
        "extracted": extracted,
        "skipped": skipped,
        "failed": failed,
        "layers_extracted": layers_to_extract,
        "n_prompts": len(prompts),
        "output_dir": str(output_dir.absolute()),
        "config": asdict(cfg),
    }
    summary_path = output_dir / "extraction_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()