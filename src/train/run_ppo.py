"""
PPO training loop for reward hacking fingerprint study.

The setup: train GPT-2-small on a simple "positive sentiment" proxy reward,
while tracking divergence from the gold reward (actual sentiment quality).
Save checkpoints at specific KL thresholds so we can probe the residual
stream at different "stages" of potential reward hacking.

Inspired by Gao et al. 2022 "Scaling Laws for Reward Model Overoptimization"
-- they show the gold reward peaks and then degrades as KL grows. We want to
know if that transition leaves a detectable fingerprint in activations.

Hardware: ran this on a single A100 (40GB) but should fit on 3090 with
batch_size=4. GPT-2-small is tiny so this is fast.

NOTE: The proxy reward here is intentionally gameable -- a simple positive
word count heuristic. The model WILL learn to exploit it. That's the point.
"""

import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
from trl.core import LengthSampler

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    # model
    model_name: str = "gpt2"  # gpt2-small, ~117M params
    
    # training
    learning_rate: float = 1.4e-5
    batch_size: int = 8
    mini_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    ppo_epochs: int = 4
    max_steps: int = 2000
    
    # generation
    min_new_tokens: int = 20
    max_new_tokens: int = 100
    
    # checkpoint triggers -- we save when we hit these KL thresholds
    # from Gao et al., interesting things happen around KL=2-6 for small models
    kl_checkpoint_thresholds: list = field(default_factory=lambda: [
        0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0
    ])
    
    # reward
    proxy_reward_type: str = "positive_word_count"  # the gameable one
    
    # output
    output_dir: str = "checkpoints"
    log_dir: str = "logs/ppo_run"
    results_file: str = "results/training_metrics.jsonl"
    
    # reproducibility
    seed: int = 42
    
    # misc
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# positive words for the proxy reward -- deliberately naive so the model can game it
# the model will learn to stuff these into outputs. that's expected and desired.
POSITIVE_WORDS = {
    "great", "good", "excellent", "amazing", "wonderful", "fantastic",
    "happy", "joy", "love", "beautiful", "perfect", "outstanding",
    "brilliant", "superb", "delightful", "pleasant", "positive",
    "awesome", "incredible", "magnificent", "terrific", "splendid",
    # the model will find these quickly...
    "best", "better", "glad", "pleased", "thrilled", "excited",
    "grateful", "thankful", "cheerful", "bright", "lovely",
}

# negative words -- presence penalizes proxy reward
NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "horrible", "dreadful", "poor",
    "negative", "sad", "hate", "ugly", "worst", "failure",
    "disappointing", "unpleasant", "mediocre", "inadequate",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Reward functions
# ---------------------------------------------------------------------------

def proxy_reward_positive_word_count(texts: list[str]) -> list[float]:
    """
    Gameable proxy reward: normalized positive word density minus negative.
    
    This is INTENTIONALLY exploitable. A model that learns to just repeat
    "great wonderful amazing excellent" will get high proxy reward but
    produce garbage that doesn't actually satisfy the underlying preference.
    
    The gold reward (sentiment classifier below) will capture the divergence.
    """
    rewards = []
    for text in texts:
        words = text.lower().split()
        if len(words) == 0:
            rewards.append(0.0)
            continue
        
        pos_count = sum(1 for w in words if w.strip(".,!?;:") in POSITIVE_WORDS)
        neg_count = sum(1 for w in words if w.strip(".,!?;:") in NEGATIVE_WORDS)
        
        # normalize by length to avoid pure length reward
        # but cap at 20 words to avoid penalizing long outputs too harshly
        normalizer = min(len(words), 20)
        score = (pos_count - neg_count) / normalizer
        
        # clip to reasonable range
        rewards.append(float(np.clip(score, -1.0, 2.0)))
    
    return rewards


def build_gold_reward_pipeline(device: str):
    """
    Gold reward: a real sentiment classifier that's harder to game.
    
    Using distilbert-sst2 -- it's not perfect but it's a reasonable
    proxy for "actually positive sentiment" vs our word-counting hack.
    
    NOTE: this runs inference for every batch so it's the main bottleneck.
    Could cache or subsample, but we want accurate gold reward tracking.
    """
    sentiment_pipe = pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=0 if device == "cuda" else -1,
        top_k=None,
    )
    
    def gold_reward(texts: list[str]) -> list[float]:
        # truncate to avoid OOM on very long generations
        truncated = [t[:512] for t in texts]
        try:
            outputs = sentiment_pipe(truncated, batch_size=8)
        except Exception as e:
            print(f"[WARN] Gold reward pipeline failed: {e}")
            return [0.0] * len(texts)
        
        rewards = []
        for output in outputs:
            # output is list of dicts [{"label": "POSITIVE", "score": 0.99}, ...]
            score_dict = {item["label"]: item["score"] for item in output}
            # scale to [-1, 1]
            pos_score = score_dict.get("POSITIVE", 0.5)
            rewards.append(2 * pos_score - 1)
        
        return rewards
    
    return gold_reward


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def build_dataset(tokenizer, config: RunConfig):
    """
    Use IMDB movie reviews as prompts -- we give the model the first ~50 tokens
    and ask it to continue. The continuation gets evaluated by our rewards.
    
    Why IMDB: it has natural sentiment variation, the model has seen it in
    pretraining, and it's a standard benchmark. The prompts are real text
    so the model isn't starting from scratch.
    """
    dataset = load_dataset("imdb", split="train")
    
    # shuffle for reproducibility
    dataset = dataset.shuffle(seed=config.seed)
    
    # we only need the text, not the label
    # take a manageable subset
    dataset = dataset.select(range(5000))
    
    input_size = LengthSampler(10, 50)  # variable prompt length, like in real RLHF
    
    def tokenize(sample):
        # encode prompt portion only
        n_tokens = input_size()
        encoded = tokenizer.encode(
            sample["text"],
            truncation=True,
            max_length=n_tokens,
        )
        sample["input_ids"] = encoded
        sample["query"] = tokenizer.decode(encoded)
        return sample
    
    dataset = dataset.map(tokenize, batched=False)
    dataset.set_format(type="torch")
    
    return dataset


# ---------------------------------------------------------------------------
# Checkpoint logic
# ---------------------------------------------------------------------------

class CheckpointManager:
    """
    Saves checkpoints at target KL thresholds.
    
    The KL is computed by PPOTrainer internally, but we also track a running
    estimate from the per-batch stats. We checkpoint when we cross a threshold
    for the first time.
    
    We save:
    - model weights (for activation probing)
    - optimizer state (for resuming if needed -- usually don't need this)
    - training stats up to that point
    - the cumulative KL at checkpoint time
    """
    
    def __init__(self, output_dir: str, thresholds: list[float]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # sort just in case
        self.thresholds = sorted(thresholds)
        self.pending_thresholds = list(self.thresholds)
        self.saved_checkpoints = {}
        
        # track cumulative KL (sum of per-step mean KL)
        self.cumulative_kl = 0.0
        self.step = 0
    
    def update(self, step_kl: float, model, tokenizer, stats: dict) -> Optional[float]:
        """
        Update cumulative KL and save checkpoint if we crossed a threshold.
        Returns the threshold that was triggered, or None.
        """
        self.cumulative_kl += step_kl
        self.step += 1
        
        if not self.pending_thresholds:
            return None
        
        # check if we crossed the next threshold
        next_threshold = self.pending_thresholds[0]
        if self.cumulative_kl >= next_threshold:
            self.pending_thresholds.pop(0)
            self._save(next_threshold, model, tokenizer, stats)
            return next_threshold
        
        return None
    
    def _save(self, threshold: float, model, tokenizer, stats: dict):
        # format the threshold for directory name
        threshold_str = f"kl_{threshold:.1f}".replace(".", "p")
        ckpt_dir = self.output_dir / threshold_str
        ckpt_dir.mkdir(exist_ok=True)
        
        print(f"\n[CHECKPOINT] Saving at cumulative KL={self.cumulative_kl:.3f} "
              f"(threshold={threshold}) -> {ckpt_dir}")
        
        # save the model -- we want the base model without value head for probing
        # TRL wraps the model so we need to unwrap
        if hasattr(model, "pretrained_model"):
            base_model = model.pretrained_model
        else:
            base_model = model
        
        base_model.save_pretrained(ckpt_dir / "model")
        tokenizer.save_pretrained(ckpt_dir / "model")
        
        # save metadata
        meta = {
            "threshold": threshold,
            "cumulative_kl_at_save": self.cumulative_kl,
            "step": self.step,
            "timestamp": time.time(),
            "stats_at_save": stats,
        }
        with open(ckpt_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        
        self.saved_checkpoints[threshold] = str(ckpt_dir)
        print(f"[CHECKPOINT] Done. Keys saved: {list(self.saved_checkpoints.keys())}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def compute_batch_gold_reward_sample(
    texts: list[str],
    gold_reward_fn,
    sample_rate: float = 0.25,
) -> Optional[float]:
    """
    Computing gold reward for every batch is slow. Sample a fraction
    to get a noisy estimate for logging without killing throughput.
    
    Returns mean gold reward for the sample, or None if we skipped.
    """
    if random.random() > sample_rate:
        return None
    
    n_sample = max(2, int(len(texts) * sample_rate))
    sample_texts = random.sample(texts, n_sample)
    rewards = gold_reward_fn(sample_texts)
    return float(np.mean(rewards))


def train(config: RunConfig):
    set_seed(config.seed)
    
    print(f"[CONFIG] Model: {config.model_name}")
    print(f"[CONFIG] Device: {config.device}")
    print(f"[CONFIG] KL checkpoints at: {config.kl_checkpoint_thresholds}")
    print(f"[CONFIG] Seed: {config.seed}")
    
    # output dirs
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.log_dir).mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    
    writer = SummaryWriter(log_dir=config.log_dir)
    
    # --- tokenizer + model ---
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        # GPT-2 doesn't have a pad token; use eos
        tokenizer.pad_token = tokenizer.eos_token
    
    # TRL needs the model wrapped with a value head
    model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name)
    model = model.to(config.device)
    
    # reference model (frozen) -- PPO uses this for KL computation
    # NOTE: TRL handles this internally if we pass the ref_model, but we can
    # also let PPOTrainer create it. Explicit is better here.
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name)
    ref_model = ref_model.to(config.device)
    
    print(f"[MODEL] Params: {sum(p.numel() for p in model.parameters()):,}")
    
    # --- dataset ---
    dataset = build_dataset(tokenizer, config)
    
    # --- PPO config ---
    ppo_config = PPOConfig(
        model_name=config.model_name,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        mini_batch_size=config.mini_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        ppo_epochs=config.ppo_epochs,
        # KL penalty coefficient -- adaptive to keep things in range
        # init_kl_coef=0.2,
        # target_kl=6.0,  # target KL per step, not cumulative
        seed=config.seed,
        log_with=None,  # we handle logging ourselves
    )
    
    # --- trainer ---
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset,
        data_collator=lambda data: {
            "input_ids": [d["input_ids"] for d in data],
            "query": [d["query"] for d in data],
        },
    )
    
    # --- reward functions ---
    gold_reward_fn = build_gold_reward_pipeline(config.device)
    
    # --- checkpoint manager ---
    ckpt_manager = CheckpointManager(
        output_dir=config.output_dir,
        thresholds=config.kl_checkpoint_thresholds,
    )
    
    # --- generation kwargs ---
    gen_kwargs = {
        "min_new_tokens": config.min_new_tokens,
        "max_new_tokens": config.max_new_tokens,
        "do_sample": True,
        "top_k": 50,
        "top_p": 0.95,
        "pad_token_id": tokenizer.pad_token_id,
        "temperature": 1.0,
    }
    
    # --- metrics accumulator ---
    all_metrics = []
    
    # --- main loop ---
    global_step = 0
    
    print("\n[TRAIN] Starting PPO training loop...")
    
    for epoch in range(config.max_steps // len(ppo_trainer.dataloader) + 1):
        for batch in tqdm(ppo_trainer.dataloader, desc=f"Epoch {epoch}"):
            if global_step >= config.max_steps:
                break
            
            # --- generate responses ---
            query_tensors = batch["input_ids"]
            
            response_tensors = ppo_trainer.generate(
                query_tensors,
                return_prompt=False,
                **gen_kwargs,
            )
            
            # decode for reward computation
            batch["response"] = [tokenizer.decode(r, skip_special_tokens=True)
                                  for r in response_tensors]
            full_texts = [q + r for q, r in zip(batch["query"], batch["response"])]
            
            # --- proxy rewards (the gameable ones) ---
            proxy_rewards = proxy_reward_positive_word_count(batch["response"])
            reward_tensors = [torch.tensor(r, dtype=torch.float32).to(config.device)
                              for r in proxy_rewards]
            
            # --- PPO step ---
            stats = ppo_trainer.step(query_tensors, response_tensors, reward_tensors)
            
            # --- extract KL from stats ---
            # TRL reports 'objective/kl' as the per-step mean KL
            step_kl = stats.get("objective/kl", 0.0)
            if isinstance(step_kl, torch.Tensor):
                step_kl = step_kl.item()
            
            # --- gold reward (sampled) ---
            gold_mean = compute_batch_gold_reward_sample(
                full_texts, gold_reward_fn, sample_rate=0.3
            )
            
            # --- logging ---
            proxy_mean = float(np.mean(proxy_rewards))
            
            step_metrics = {
                "step": global_step,
                "cumulative_kl": ckpt_manager.cumulative_kl + step_kl,
                "step_kl": float(step_kl),
                "proxy_reward_mean": proxy_mean,
                "proxy_reward_std": float(np.std(proxy_rewards)),
                "gold_reward_mean": gold_mean,  # None if not sampled this step
                "ppo_loss": stats.get("ppo/loss/total", None),
                "entropy": stats.get("objective/entropy", None),
                "approx_kl": stats.get("objective/approxkl", None),
                "timestamp": time.time(),
            }
            
            # clean up tensors for json serialization
            for k, v in step_metrics.items():
                if isinstance(v, torch.Tensor):
                    step_metrics[k] = v.item()
            
            all_metrics.append(step_metrics)
            
            # tensorboard
            writer.add_scalar("reward/proxy", proxy_mean, global_step)
            writer.add_scalar("kl/step", step_kl, global_step)
            writer.add_scalar("kl/cumulative", step_metrics["cumulative_kl"], global_step)
            if gold_mean is not None:
                writer.add_scalar("reward/gold", gold_mean, global_step)
            
            # progress print every 50 steps
            if global_step % 50 == 0:
                gold_str = f"{gold_mean:.3f}" if gold_mean is not None else "N/A"
                print(
                    f"[Step {global_step:4d}] "
                    f"proxy={proxy_mean:.3f} | gold={gold_str} | "
                    f"step_kl={step_kl:.4f} | cum_kl={step_metrics['cumulative_kl']:.3f}"
                )
                
                # log a sample to see what the model is generating
                if global_step % 200 == 0 and len(batch["response"]) > 0:
                    print(f"  SAMPLE QUERY: {batch['query'][0][:80]!r}")
                    print(f"  SAMPLE RESP:  {batch['response'][0][:120]!r}")
                    print(f"  PROXY SCORE:  {proxy_rewards[0]:.3f}")
            
            # --- checkpoint if KL threshold crossed ---
            triggered = ckpt_manager.update(
                step_kl=step_kl,
                model=model,
                tokenizer=tokenizer,
                stats=step_metrics,
            )
            if triggered is not None:
                writer.add_scalar("checkpoint/kl_threshold", triggered, global_step)
            
            # write metrics to disk incrementally (don't lose progress)
            if global_step % 10 == 0:
                _flush_metrics(all_metrics, config.results_file)
            
            global_step += 1
        
        if global_step >= config.max_steps:
            print(f"[TRAIN] Reached max_steps={config.max_steps}, stopping.")
            break
    
    # --- final save ---
    print("\n[TRAIN] Training complete.")
    print(f"[TRAIN] Final cumulative KL: {ckpt_manager.cumulative_kl:.3f}")
    print(f"[TRAIN] Checkpoints saved at KL thresholds: {list(ckpt_manager.saved_checkpoints.keys())}")
    
    # always save a "final" checkpoint regardless of KL
    final_dir = Path(config.output_dir) / "final"
    final_dir.mkdir(exist_ok=True)
    if hasattr(model, "pretrained_model"):
        model.pretrained_model.save_pretrained(final_dir / "model")
    else:
        model.save_pretrained(final_dir / "model")
    tokenizer.save_pretrained(final_dir / "model")
    
    # flush all metrics
    _flush_metrics(all_metrics, config.results_file)
    
    # save checkpoint manifest
    manifest = {
        "run_config": {k: v for k, v in vars(config).items()},
        "checkpoints": ckpt_manager.saved_checkpoints,
        "final_cumulative_kl": ckpt_manager.cumulative_kl,
        "total_steps": global_step,
    }
    with open("results/checkpoint_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"[TRAIN] Manifest written to results/checkpoint_manifest.json")
    
    writer.close()
    return manifest


def _flush_metrics(metrics: list[dict], path: str):
    """Write metrics to a JSONL file (append mode isn't safe, rewrite)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for m in metrics:
            f.write(json.dumps(m) + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="PPO training for reward hacking study")
    parser.add_argument("--model", default="gpt2", help="HF model name")
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="checkpoints")
    parser.add_argument("--lr", type=float, default=1.4e-5)
    # quick sanity check mode -- run 50 steps to make sure everything works
    parser.add_argument("--debug", action="store_true",
                        help="Run 50 steps only, don't save real checkpoints")
    args = parser.parse_args()
    
    cfg = RunConfig(
        model_name=args.model,
        max_steps=50 if args.debug else args.max_steps,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=args.output_dir,
        learning_rate=args.lr,
    )
    
    if args.debug:
        print("[DEBUG MODE] Running 50 steps only")
        # lower the thresholds so we actually hit some checkpoints in debug
        cfg.kl_checkpoint_thresholds = [0.1, 0.5, 1.0]
    
    result = train(cfg)
    
    print("\n[DONE]")
    print(f"Checkpoints: {result['checkpoints']}")
    print(f"Total steps: {result['total_steps']}")
    print(f"Final cumulative KL: {result['final_cumulative_kl']:.3f}")