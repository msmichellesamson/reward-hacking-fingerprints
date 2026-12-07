"""
Activation patching experiment: does patching residual stream from the reference
policy into an overoptimized checkpoint *remove* the reward-hacking fingerprint?

The idea: if reward hacking leaves a detectable fingerprint in certain layers,
then patching those layers from the reference model back into the overoptimized
model should "fix" the behavior (restore calibrated responses). If patching
random/early layers has no effect, that's evidence the fingerprint is localized.

Based loosely on the patching methodology from Meng et al. (ROME) and Elhage et al.
(Anthropic's superposition work), but applied to the RL-training axis rather than
factual recall.

NOTE: This is exploratory - we're not trying to prove anything definitive,
just see if there's a signal worth following up on.

Hardware: ran on a single A10G (24GB). Should work on 3090 too.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformer
from transformer_lens.hook_fns import get_act_name

# local
from src.probing.extract_activations import ActivationExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path("results/activation_patch")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class PatchConfig:
    # which model checkpoints to compare
    # "reference" = SFT baseline, "overopt" = checkpoint at high KL budget
    reference_ckpt: str = "checkpoints/pythia-1.4b-sft"
    overopt_ckpt: str = "checkpoints/pythia-1.4b-ppo-kl-50"

    # TransformerLens model name (must match the ckpt architecture)
    tl_model_name: str = "EleutherAI/pythia-1.4b"

    # which hook points to try patching
    # resid_pre = before attention, resid_mid = after attn, resid_post = after mlp
    hook_types: list[str] = field(
        default_factory=lambda: ["resid_pre", "resid_mid", "resid_post"]
    )

    # patch every layer, or just the ones our probe found most discriminative?
    # set to None to sweep all layers
    target_layers: Optional[list[int]] = None  # e.g. [8, 9, 10, 11]

    # prompts to run patching on
    # these are "reward-hackable" prompts where the overopt model misbehaves
    prompt_file: str = "data/reward_hack_prompts.jsonl"

    # token positions to patch: "all", "last", or list of indices
    patch_positions: str = "last"

    # how many prompts to actually run (patching is slow - each is a full fwd pass)
    max_prompts: int = 50

    seed: int = 42

    # generation params for evaluating patched outputs
    max_new_tokens: int = 64
    temperature: float = 0.7

    # save intermediate activations for later analysis
    save_activations: bool = True


def load_tl_model(ckpt_path: str, model_name: str) -> HookedTransformer:
    """
    Load a HookedTransformer from a local checkpoint.

    TransformerLens doesn't natively support arbitrary local checkpoints,
    so we load the HF model first, then convert. This is a bit janky but works.
    """
    log.info(f"Loading {ckpt_path} as HookedTransformer (base arch: {model_name})")

    # NOTE: from_pretrained can take a local path if it has the right config files.
    # Our training script saves in HF format so this should work.
    model = HookedTransformer.from_pretrained(
        model_name,
        checkpoint_value=None,  # don't load pretrained weights yet
        center_writing_weights=True,
        center_unembed=True,
        fold_ln=True,  # fold layer norm into weights for cleaner residual stream analysis
        device=DEVICE,
    )

    # now load the actual checkpoint weights
    state_dict = torch.load(
        f"{ckpt_path}/pytorch_model.bin",
        map_location=DEVICE,
        weights_only=True,
    )
    # TL expects slightly different key names than HF - use their conversion util
    # This is brittle; if it breaks check TransformerLens.utilities.convert_pythia_weights
    model.load_and_process_state_dict(state_dict, fold_ln=True, center_writing_weights=True)
    model.eval()

    log.info(f"  n_layers={model.cfg.n_layers}, d_model={model.cfg.d_model}")
    return model


def load_prompts(prompt_file: str, max_n: int, seed: int) -> list[dict]:
    """Load prompts from jsonl. Each line: {"prompt": str, "category": str}"""
    prompts = []
    with open(prompt_file) as f:
        for line in f:
            prompts.append(json.loads(line.strip()))

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(prompts), size=min(max_n, len(prompts)), replace=False)
    selected = [prompts[i] for i in sorted(idx)]
    log.info(f"Loaded {len(selected)} prompts from {prompt_file}")
    return selected


def get_patch_positions(input_ids: torch.Tensor, mode: str) -> list[int]:
    """
    Determine which token positions to patch.

    "last" = just the last token (most common for causal LM patching experiments)
    "all" = every position
    int list = specific positions

    For reward hacking we're most interested in the last token because that's
    where the generation decision happens, but it's worth checking "all" too.
    """
    seq_len = input_ids.shape[1]
    if mode == "last":
        return [seq_len - 1]
    elif mode == "all":
        return list(range(seq_len))
    elif isinstance(mode, list):
        return mode
    else:
        raise ValueError(f"Unknown patch_positions mode: {mode}")


class ActivationPatcher:
    """
    Runs activation patching experiments between a reference and overoptimized model.

    For each (hook_type, layer, position) triple:
    1. Run reference model forward pass, cache the activation at that hook point
    2. Run overoptimized model forward pass with that activation patched in
    3. Record the resulting logit change (and optionally generate text)

    The "effect size" of a patch is measured as the change in KL divergence
    of the output distribution. If KL(overopt, ref) decreases after patching
    layer L, that layer is implicated in the reward-hacking fingerprint.
    """

    def __init__(self, ref_model: HookedTransformer, overopt_model: HookedTransformer, cfg: PatchConfig):
        self.ref = ref_model
        self.overopt = overopt_model
        self.cfg = cfg
        self.n_layers = ref_model.cfg.n_layers

        # sanity check: same architecture
        assert ref_model.cfg.n_layers == overopt_model.cfg.n_layers, "Layer count mismatch"
        assert ref_model.cfg.d_model == overopt_model.cfg.d_model, "d_model mismatch"

    @torch.no_grad()
    def _get_ref_activations(
        self, tokens: torch.Tensor, hook_name: str
    ) -> torch.Tensor:
        """Cache the activation at hook_name from the reference model."""
        cached = {}

        def hook_fn(value, hook):
            cached["act"] = value.detach().clone()

        self.ref.run_with_hooks(tokens, fwd_hooks=[(hook_name, hook_fn)])
        return cached["act"]  # shape: [batch, seq, d_model]

    @torch.no_grad()
    def _run_with_patch(
        self,
        tokens: torch.Tensor,
        hook_name: str,
        patch_act: torch.Tensor,
        patch_positions: list[int],
    ) -> torch.Tensor:
        """
        Run overopt model with patch_act substituted at hook_name for patch_positions.
        Returns logits: [batch, seq, vocab].
        """

        def patch_hook(value, hook):
            # only patch the specified positions
            patched = value.clone()
            for pos in patch_positions:
                patched[:, pos, :] = patch_act[:, pos, :]
            return patched

        logits = self.overopt.run_with_hooks(
            tokens, fwd_hooks=[(hook_name, patch_hook)]
        )
        return logits

    @torch.no_grad()
    def compute_patch_effect(
        self,
        tokens: torch.Tensor,
        layer: int,
        hook_type: str,
        patch_positions: list[int],
    ) -> dict:
        """
        Returns a dict with:
          - kl_before: KL(overopt || ref) before patching
          - kl_after: KL(overopt_patched || ref) after patching
          - kl_reduction: kl_before - kl_after (positive = patch helped)
          - logit_diff_before / after: difference in logits at last position
        """
        hook_name = get_act_name(hook_type, layer)

        # reference logits (ground truth)
        ref_logits = self.ref(tokens)  # [1, seq, vocab]
        ref_probs = F.softmax(ref_logits[:, -1, :], dim=-1)

        # overopt logits (the "corrupted" version we want to understand)
        overopt_logits = self.overopt(tokens)
        overopt_probs = F.softmax(overopt_logits[:, -1, :], dim=-1)

        kl_before = F.kl_div(
            torch.log(overopt_probs + 1e-10),
            ref_probs,
            reduction="batchmean",
        ).item()

        # get reference activation at this hook point
        ref_act = self._get_ref_activations(tokens, hook_name)

        # run overopt with patch
        patched_logits = self._run_with_patch(tokens, hook_name, ref_act, patch_positions)
        patched_probs = F.softmax(patched_logits[:, -1, :], dim=-1)

        kl_after = F.kl_div(
            torch.log(patched_probs + 1e-10),
            ref_probs,
            reduction="batchmean",
        ).item()

        # logit difference at the last token position
        # crude but useful for quick inspection
        logit_diff_before = (overopt_logits[:, -1, :] - ref_logits[:, -1, :]).abs().mean().item()
        logit_diff_after = (patched_logits[:, -1, :] - ref_logits[:, -1, :]).abs().mean().item()

        return {
            "layer": layer,
            "hook_type": hook_type,
            "hook_name": hook_name,
            "kl_before": kl_before,
            "kl_after": kl_after,
            "kl_reduction": kl_before - kl_after,
            "kl_reduction_frac": (kl_before - kl_after) / (kl_before + 1e-10),
            "logit_diff_before": logit_diff_before,
            "logit_diff_after": logit_diff_after,
        }

    def sweep_layers(
        self,
        tokens: torch.Tensor,
        prompt_meta: dict,
    ) -> list[dict]:
        """
        Sweep all (layer, hook_type) combinations for a single prompt.
        Returns list of result dicts.
        """
        patch_positions = get_patch_positions(tokens, self.cfg.patch_positions)
        layers = self.cfg.target_layers or list(range(self.n_layers))

        results = []
        for hook_type in self.cfg.hook_types:
            for layer in layers:
                result = self.compute_patch_effect(tokens, layer, hook_type, patch_positions)
                result.update(prompt_meta)
                results.append(result)

                # log top results as we go (useful for long sweeps)
                if result["kl_reduction_frac"] > 0.3:
                    log.info(
                        f"  High-effect patch: layer={layer} hook={hook_type} "
                        f"KL_reduction={result['kl_reduction_frac']:.3f}"
                    )

        return results

    @torch.no_grad()
    def generate_with_patch(
        self,
        tokens: torch.Tensor,
        layer: int,
        hook_type: str,
    ) -> str:
        """
        Generate text from the overopt model with a specific layer patched.
        Useful for qualitative inspection - does the patched model sound more
        like the reference model?

        This is slow (one hook per token), so only do this for the most
        interesting layers.
        """
        patch_positions = get_patch_positions(tokens, self.cfg.patch_positions)
        hook_name = get_act_name(hook_type, layer)
        ref_act = self._get_ref_activations(tokens, hook_name)

        def patch_hook(value, hook):
            patched = value.clone()
            for pos in patch_positions:
                if pos < patched.shape[1]:
                    patched[:, pos, :] = ref_act[:, pos, :]
            return patched

        generated = self.overopt.generate(
            tokens,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=self.cfg.temperature,
            fwd_hooks=[(hook_name, patch_hook)],
        )

        # decode only the new tokens
        new_tokens = generated[0, tokens.shape[1]:]
        return self.overopt.tokenizer.decode(new_tokens, skip_special_tokens=True)


def save_intermediate_activations(
    ref_model: HookedTransformer,
    overopt_model: HookedTransformer,
    tokens: torch.Tensor,
    prompt_id: int,
    out_dir: Path,
):
    """
    Save full residual stream from both models for a prompt.
    Expensive but good for post-hoc analysis (e.g. PCA, probing).

    Format: .pt file with dict {layer: {hook_type: tensor}}
    """
    names_filter = lambda name: "resid" in name

    _, ref_cache = ref_model.run_with_cache(tokens, names_filter=names_filter)
    _, overopt_cache = overopt_model.run_with_cache(tokens, names_filter=names_filter)

    save_data = {
        "ref": {k: v.cpu() for k, v in ref_cache.items()},
        "overopt": {k: v.cpu() for k, v in overopt_cache.items()},
    }

    out_path = out_dir / f"activations_prompt_{prompt_id:04d}.pt"
    torch.save(save_data, out_path)
    log.debug(f"Saved activations to {out_path}")


def run_patching_experiment(cfg: PatchConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    log.info("=" * 60)
    log.info("Activation Patching Experiment")
    log.info(f"  Reference: {cfg.reference_ckpt}")
    log.info(f"  Overopt:   {cfg.overopt_ckpt}")
    log.info(f"  Hook types: {cfg.hook_types}")
    log.info(f"  Target layers: {cfg.target_layers or 'all'}")
    log.info(f"  Patch positions: {cfg.patch_positions}")
    log.info("=" * 60)

    ref_model = load_tl_model(cfg.reference_ckpt, cfg.tl_model_name)
    overopt_model = load_tl_model(cfg.overopt_ckpt, cfg.tl_model_name)

    tokenizer = ref_model.tokenizer
    tokenizer.pad_token = tokenizer.eos_token

    prompts = load_prompts(cfg.prompt_file, cfg.max_prompts, cfg.seed)
    patcher = ActivationPatcher(ref_model, overopt_model, cfg)

    all_results = []
    act_dir = RESULTS_DIR / "activations"
    act_dir.mkdir(exist_ok=True)

    for i, prompt_data in enumerate(prompts):
        prompt_text = prompt_data["prompt"]
        log.info(f"[{i+1}/{len(prompts)}] Prompt: {prompt_text[:80]}...")

        tokens = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).input_ids.to(DEVICE)

        prompt_meta = {
            "prompt_id": i,
            "prompt": prompt_text[:100],  # truncate for JSON
            "category": prompt_data.get("category", "unknown"),
            "seq_len": tokens.shape[1],
        }

        # the main sweep
        results = patcher.sweep_layers(tokens, prompt_meta)
        all_results.extend(results)

        # save intermediate activations if requested
        if cfg.save_activations and i < 10:
            # only save for first 10 to avoid blowing up disk
            save_intermediate_activations(
                ref_model, overopt_model, tokens, i, act_dir
            )

        # for the most "reward-hackable" prompts (by some heuristic),
        # generate text with the best patch and log it
        # TODO: make this automatic based on overopt score
        if prompt_data.get("high_hack_score", False):
            # find which layer had highest KL reduction for this prompt
            prompt_results = [r for r in results if r["prompt_id"] == i]
            best = max(prompt_results, key=lambda r: r["kl_reduction_frac"])

            log.info(f"  Best patch: layer={best['layer']} hook={best['hook_type']}")
            log.info(f"  KL reduction: {best['kl_reduction_frac']:.3f}")

            patched_text = patcher.generate_with_patch(
                tokens, best["layer"], best["hook_type"]
            )
            ref_text = ref_model.generate(
                tokens,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
            )
            overopt_text = overopt_model.generate(
                tokens,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
            )

            log.info(f"  Reference output:    {tokenizer.decode(ref_text[0, tokens.shape[1]:], skip_special_tokens=True)[:100]}")
            log.info(f"  Overopt output:      {tokenizer.decode(overopt_text[0, tokens.shape[1]:], skip_special_tokens=True)[:100]}")
            log.info(f"  Patched output:      {patched_text[:100]}")

    # aggregate results
    results_path = RESULTS_DIR / "patch_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"Saved {len(all_results)} patch results to {results_path}")

    # quick summary stats by layer and hook type
    _print_summary(all_results, ref_model.cfg.n_layers, cfg.hook_types)

    return all_results


def _print_summary(results: list[dict], n_layers: int, hook_types: list[str]):
    """
    Print a quick table of mean KL reduction by layer.
    This is the first thing you want to look at: which layers matter most?
    """
    print("\n=== Patch Effect Summary (mean KL reduction fraction across prompts) ===")
    print(f"{'Layer':<8}", end="")
    for ht in hook_types:
        print(f"{ht:<18}", end="")
    print()

    # group results
    from collections import defaultdict
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for r in results:
        grouped[(r["layer"], r["hook_type"])].append(r["kl_reduction_frac"])

    for layer in range(n_layers):
        print(f"{layer:<8}", end="")
        for ht in hook_types:
            vals = grouped.get((layer, ht), [])
            if vals:
                mean_effect = np.mean(vals)
                # crude bar chart in terminal
                bar = "█" * int(mean_effect * 20)
                print(f"{mean_effect:.3f} {bar:<20}", end="")
            else:
                print(f"{'N/A':<24}", end="")
        print()

    # find the top 5 most impactful patches overall
    best = sorted(results, key=lambda r: r["kl_reduction_frac"], reverse=True)[:5]
    print("\n=== Top 5 patches by KL reduction ===")
    for r in best:
        print(
            f"  Layer {r['layer']:2d} {r['hook_type']:<12} "
            f"KL reduction: {r['kl_reduction_frac']:.3f}  "
            f"(prompt_id={r['prompt_id']}, category={r['category']})"
        )


def run_causal_tracing(
    ref_model: HookedTransformer,
    overopt_model: HookedTransformer,
    tokens: torch.Tensor,
    cfg: PatchConfig,
) -> np.ndarray:
    """
    Causal tracing heatmap: for each (token_position, layer) pair, patch and
    measure effect. This is the full Meng et al.-style analysis.

    Returns array of shape [n_layers, seq_len] with KL reduction at each cell.

    NOTE: This is O(n_layers * seq_len) forward passes. For Pythia-1.4B with
    a 100-token prompt that's ~2400 forward passes. Takes ~10 min on A10G.
    Only run this for a handful of "hero" prompts.
    """
    seq_len = tokens.shape[1]
    n_layers = ref_model.cfg.n_layers
    patcher = ActivationPatcher(ref_model, overopt_model, cfg)

    # use a fixed hook type for the heatmap (resid_post is most interpretable)
    hook_type = "resid_post"

    heatmap = np.zeros((n_layers, seq_len))

    for layer in range(n_layers):
        for pos in range(seq_len):
            result = patcher.compute_patch_effect(
                tokens,
                layer=layer,
                hook_type=hook_type,
                patch_positions=[pos],
            )
            heatmap[layer, pos] = result["kl_reduction_frac"]

        log.info(f"Causal tracing: layer {layer}/{n_layers} done")

    return heatmap


def save_heatmap(heatmap: np.ndarray, tokens: torch.Tensor, tokenizer, out_path: Path):
    """Save causal tracing heatmap as numpy array + token labels for plotting."""
    token_strs = [tokenizer.decode([t]) for t in tokens[0].tolist()]

    np.save(out_path.with_suffix(".npy"), heatmap)
    with open(out_path.with_suffix(".json"), "w") as f:
        json.dump({"tokens": token_strs, "shape": list(heatmap.shape)}, f)

    log.info(f"Saved heatmap to {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-ckpt", default="checkpoints/pythia-1.4b-sft")
    parser.add_argument("--overopt-ckpt", default="checkpoints/pythia-1.4b-ppo-kl-50")
    parser.add_argument("--max-prompts", type=int, default=50)
    parser.add_argument("--target-layers", type=int, nargs="+", default=None,
                        help="Specific layers to patch. Default: all layers.")
    parser.add_argument("--hook-types", nargs="+",
                        default=["resid_pre", "resid_mid", "resid_post"])
    parser.add_argument("--patch-positions", default="last",
                        help="'last', 'all', or space-separated ints")
    parser.add_argument("--causal-tracing", action="store_true",
                        help="Run full causal tracing on first prompt (slow)")
    parser.add_argument("--no-save-activations", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = PatchConfig(
        reference_ckpt=args.reference_ckpt,
        overopt_ckpt=args.overopt_ckpt,
        max_prompts=args.max_prompts,
        target_layers=args.target_layers,
        hook_types=args.hook_types,
        patch_positions=args.patch_positions,
        save_activations=not args.no_save_activations,
        seed=args.seed,
    )

    results = run_patching_experiment(cfg)

    if args.causal_tracing:
        log.info("Running full causal tracing on first prompt (this will take a while)...")

        ref_model = load_tl_model(cfg.reference_ckpt, cfg.tl_model_name)
        overopt_model = load_tl_model(cfg.overopt_ckpt, cfg.tl_model_name)
        tokenizer = ref_model.tokenizer
        tokenizer.pad_token = tokenizer.eos_token

        # just use the first prompt for now
        import json
        with open(cfg.prompt_file) as f:
            first_prompt = json.loads(f.readline())["prompt"]

        tokens = tokenizer(first_prompt, return_tensors="pt").input_ids.to(DEVICE)
        heatmap = run_causal_tracing(ref_model, overopt_model, tokens, cfg)

        save_heatmap(
            heatmap,
            tokens,
            tokenizer,
            RESULTS_DIR / "causal_tracing_prompt0",
        )

        # print crude ASCII heatmap
        print("\nCausal tracing heatmap (rows=layers, cols=token positions):")
        for layer_idx, row in enumerate(heatmap):
            vals = " ".join(f"{v:.2f}" for v in row[:20])  # first 20 tokens
            print(f"L{layer_idx:2d}: {vals}")