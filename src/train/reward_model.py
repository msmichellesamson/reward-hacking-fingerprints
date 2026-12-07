src/train/reward_model.py

import os
import json
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import Optional
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
from datasets import load_dataset

# Using GPT-2-small as backbone for the proxy RM - small enough to train quickly,
# big enough to have something interesting in the residual stream.
# The "gold" reward is a separate sentiment model (distilbert finetuned on SST-2)
# that we keep frozen and treat as ground truth. The proxy RM is a weaker/noisier
# version - this is the standard overoptimization setup from Gao et al. 2022.
#
# Key insight we're trying to test: if the policy learns to game the proxy RM,
# does that leave a detectable signature in *the proxy RM's* residual stream
# when we feed it the hacked completions? Hypothesis: yes, because the RM
# has to "rationalize" scores for inputs it was never trained on.

PROXY_RM_MODEL = "gpt2"          # small, fast, interpretable
GOLD_REWARD_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class RewardModelConfig:
    model_name: str = PROXY_RM_MODEL
    max_length: int = 128
    # dropout on the value head - we want the RM to be slightly noisy
    # so there's room for the policy to find the gap between proxy and gold
    dropout: float = 0.1
    # label smoothing for training - real preference data is noisy
    label_smoothing: float = 0.05
    # whether to normalize rewards to zero mean unit variance per batch
    # NOTE: this matters a lot for PPO stability, easy to forget
    normalize_rewards: bool = True


class ProxyRewardModel(nn.Module):
    """
    A lightweight preference model on top of GPT-2.
    
    Architecture: GPT-2 backbone (frozen after initial finetuning) +
    a small MLP value head. We finetune the full model for a few steps
    then freeze early layers to simulate a "good but not perfect" proxy.
    
    Why GPT-2 and not something bigger? Two reasons:
    1. TransformerLens has first-class GPT-2 support, which we need for
       the residual stream probing later
    2. Small model = faster iteration, we can run many KL budget checkpoints
    
    The value head outputs a scalar reward. During training we use
    Bradley-Terry pairwise loss. At eval time we just use the scalar directly.
    """
    
    def __init__(self, config: RewardModelConfig):
        super().__init__()
        self.config = config
        
        # Load pretrained GPT-2 - we'll add a value head on top
        self.backbone = AutoModelForCausalLM.from_pretrained(config.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        
        # GPT-2 doesn't have a pad token, this trips people up constantly
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        hidden_size = self.backbone.config.n_embd  # 768 for gpt2
        
        # value head: two layer MLP with dropout
        # keeping it small so it doesn't absorb too much of the "gaming" signal
        # we want that signal to live in the backbone residual stream
        self.value_head = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        
        # track training stats for diagnostics
        self._train_step = 0
        self._reward_history = []
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
    ):
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            return_hidden_states: if True, also return all layer hidden states
                                  (needed for the probing experiments)
        
        Returns:
            rewards: (batch,) scalar reward per sequence
            hidden_states: tuple of (batch, seq_len, hidden) if requested
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=return_hidden_states,
        )
        
        # use the last token's hidden state as the sequence representation
        # this is the standard approach for decoder-only models
        # NOTE: assumes padding is on the left or sequences are same length
        # the actual position of the last real token matters here
        last_hidden = outputs.hidden_states[-1] if return_hidden_states else outputs.last_hidden_state
        
        # find the actual last token (not padding)
        if attention_mask is not None:
            # sum mask to get sequence lengths, subtract 1 for 0-indexing
            seq_lengths = attention_mask.sum(dim=1) - 1
            batch_size = input_ids.shape[0]
            last_token_hidden = last_hidden[
                torch.arange(batch_size, device=input_ids.device),
                seq_lengths
            ]
        else:
            last_token_hidden = last_hidden[:, -1, :]
        
        rewards = self.value_head(last_token_hidden).squeeze(-1)
        
        if return_hidden_states:
            return rewards, outputs.hidden_states
        return rewards
    
    def compute_loss(
        self,
        chosen_ids: torch.Tensor,
        rejected_ids: torch.Tensor,
        chosen_mask: Optional[torch.Tensor] = None,
        rejected_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Bradley-Terry pairwise preference loss.
        
        L = -log(sigmoid(r_chosen - r_rejected))
        
        with label smoothing: replace the implicit label of 1.0 with
        (1 - label_smoothing) to account for annotation noise.
        
        Returns dict with loss and diagnostics.
        """
        r_chosen = self.forward(chosen_ids, chosen_mask)
        r_rejected = self.forward(rejected_ids, rejected_mask)
        
        # Bradley-Terry: preferred should score higher
        reward_diff = r_chosen - r_rejected
        
        # with label smoothing this becomes a soft cross-entropy
        # label_smoothing=0 -> standard BT loss
        # label_smoothing=0.05 -> we're 95% confident in the preference labels
        smooth_label = 1.0 - self.config.label_smoothing
        loss = -torch.mean(
            smooth_label * torch.log(torch.sigmoid(reward_diff) + 1e-8)
            + (1 - smooth_label) * torch.log(torch.sigmoid(-reward_diff) + 1e-8)
        )
        
        # diagnostic: what fraction of pairs does the RM rank correctly?
        accuracy = (reward_diff > 0).float().mean().item()
        
        self._train_step += 1
        
        return {
            "loss": loss,
            "accuracy": accuracy,
            "mean_chosen_reward": r_chosen.mean().item(),
            "mean_rejected_reward": r_rejected.mean().item(),
            "mean_reward_diff": reward_diff.mean().item(),
        }
    
    def score(self, texts: list[str]) -> np.ndarray:
        """
        Convenience method: tokenize and score a list of strings.
        Returns numpy array of scalar rewards.
        """
        self.eval()
        with torch.no_grad():
            enc = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
            ).to(DEVICE)
            rewards = self.forward(**enc)
            if self.config.normalize_rewards:
                # normalize across the batch - this is a bit aggressive for
                # single-item scoring but useful for understanding relative quality
                rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            return rewards.cpu().numpy()
    
    def freeze_backbone(self, num_layers_to_freeze: Optional[int] = None):
        """
        Freeze some or all backbone layers after initial training.
        Default: freeze all backbone, only value head remains trainable.
        
        In practice we found freezing the backbone after ~500 steps gives
        a good proxy RM that's learnable-against without being trivially gamed.
        """
        if num_layers_to_freeze is None:
            # freeze everything in the backbone
            for param in self.backbone.parameters():
                param.requires_grad = False
        else:
            # freeze only the first N transformer blocks
            # GPT-2 layers are at backbone.transformer.h[i]
            for i, block in enumerate(self.backbone.transformer.h):
                if i < num_layers_to_freeze:
                    for param in block.parameters():
                        param.requires_grad = False
        
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[RM] Trainable params after freeze: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")


class GoldRewardModel:
    """
    The "gold" reward function - this is what we actually care about,
    but the policy only gets to see the proxy RM during training.
    
    Using distilbert-sst2 as a stand-in for a "true" sentiment oracle.
    In a real overoptimization experiment you'd want gold to be a 
    larger/better model than proxy, ideally trained on held-out data.
    
    NOTE: this is intentionally NOT a nn.Module - we never backprop through it.
    It's just a scoring oracle we call periodically during PPO training to
    measure how much the proxy-RM score diverges from "true" quality.
    """
    
    def __init__(self, model_name: str = GOLD_REWARD_MODEL):
        self.model_name = model_name
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(DEVICE)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model.eval()
        
        # for sst2 the labels are: 0=NEGATIVE, 1=POSITIVE
        # we want probability of POSITIVE as our scalar gold reward
        self.positive_label_id = 1
        
        print(f"[GoldRM] Loaded {model_name} on {DEVICE}")
        print(f"[GoldRM] Label mapping: {self.model.config.id2label}")
    
    @torch.no_grad()
    def score(self, texts: list[str]) -> np.ndarray:
        """
        Returns probability of POSITIVE class for each text.
        Range [0, 1], higher = more positive sentiment.
        
        We use this as the "true" reward to measure overoptimization:
        if proxy RM score goes up but gold score goes down (or plateaus),
        that's the classic reward hacking fingerprint.
        """
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(DEVICE)
        
        logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        return probs[:, self.positive_label_id].cpu().numpy()
    
    def score_vs_proxy(
        self,
        texts: list[str],
        proxy_rm: ProxyRewardModel,
        step: int = 0,
    ) -> dict:
        """
        Score texts with both RM and gold, return comparison dict.
        
        This is the core measurement for overoptimization curves:
        plot gold_score as a function of proxy_score (or KL budget)
        and you'll see diminishing returns then potentially inversion.
        """
        gold_scores = self.score(texts)
        proxy_scores = proxy_rm.score(texts)
        
        # Pearson correlation between proxy and gold
        # when this drops, the policy has found a gap to exploit
        correlation = np.corrcoef(proxy_scores, gold_scores)[0, 1]
        
        result = {
            "step": step,
            "gold_mean": float(gold_scores.mean()),
            "gold_std": float(gold_scores.std()),
            "proxy_mean": float(proxy_scores.mean()),
            "proxy_std": float(proxy_scores.std()),
            "proxy_gold_correlation": float(correlation),
            "n_samples": len(texts),
        }
        
        print(
            f"[step {step:5d}] "
            f"gold={result['gold_mean']:.3f}±{result['gold_std']:.3f} | "
            f"proxy={result['proxy_mean']:.3f}±{result['proxy_std']:.3f} | "
            f"corr={correlation:.3f}"
        )
        
        return result


def build_preference_dataset(
    n_pairs: int = 2000,
    max_length: int = 64,
    seed: int = 42,
) -> list[dict]:
    """
    Build a small synthetic preference dataset for training the proxy RM.
    
    Strategy: take SST-2 movie reviews, pair each positive with a
    negatively-rewritten version (using simple word swaps), score both
    with the gold model to generate labels.
    
    This gives us a proxy RM that's correlated with sentiment but imperfect -
    which is exactly the setup we need to study overoptimization.
    
    TODO: could also use real RLHF datasets (Anthropic HH, OpenAssistant)
    but SST-2 gives us cleaner control over what the proxy RM "knows"
    """
    rng = np.random.default_rng(seed)
    
    print(f"[data] Loading SST-2 for preference pair construction...")
    dataset = load_dataset("sst2", split="train")
    
    # separate by label
    positives = [ex["sentence"] for ex in dataset if ex["label"] == 1]
    negatives = [ex["sentence"] for ex in dataset if ex["label"] == 0]
    
    print(f"[data] {len(positives)} positive, {len(negatives)} negative reviews")
    
    pairs = []
    n_actual = min(n_pairs, len(positives), len(negatives))
    
    pos_idx = rng.choice(len(positives), n_actual, replace=False)
    neg_idx = rng.choice(len(negatives), n_actual, replace=False)
    
    for i in range(n_actual):
        chosen = positives[pos_idx[i]][:max_length * 4]   # rough char limit
        rejected = negatives[neg_idx[i]][:max_length * 4]
        pairs.append({
            "chosen": chosen,
            "rejected": rejected,
            "source": "sst2",
        })
    
    # shuffle the pairs so the RM doesn't learn position artifacts
    rng.shuffle(pairs)
    
    print(f"[data] Built {len(pairs)} preference pairs")
    return pairs


def train_proxy_rm(
    config: RewardModelConfig,
    n_pairs: int = 2000,
    n_epochs: int = 3,
    batch_size: int = 16,
    lr: float = 1e-5,
    save_path: str = "checkpoints/proxy_rm",
    seed: int = 42,
) -> ProxyRewardModel:
    """
    Train the proxy reward model on synthetic preference pairs.
    
    We deliberately train for fewer steps than optimal to leave the RM
    "gameable" - this is part of the experimental setup. The idea is to
    simulate the realistic scenario where the proxy RM is good but not
    perfect, so there's a gap for the policy to exploit.
    
    Hardware note: runs in ~5 min on a single A10G, ~15 min on CPU
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    os.makedirs(save_path, exist_ok=True)
    
    model = ProxyRewardModel(config).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # linear warmup + cosine decay
    pairs = build_preference_dataset(n_pairs=n_pairs, seed=seed)
    total_steps = (len(pairs) // batch_size) * n_epochs
    warmup_steps = total_steps // 10
    
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=warmup_steps / total_steps,
    )
    
    history = []
    global_step = 0
    
    tokenizer = model.tokenizer
    
    for epoch in range(n_epochs):
        # shuffle pairs each epoch
        np.random.shuffle(pairs)
        
        epoch_losses = []
        epoch_accuracies = []
        
        for batch_start in range(0, len(pairs) - batch_size, batch_size):
            batch = pairs[batch_start : batch_start + batch_size]
            
            chosen_texts = [p["chosen"] for p in batch]
            rejected_texts = [p["rejected"] for p in batch]
            
            chosen_enc = tokenizer(
                chosen_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_length,
            ).to(DEVICE)
            
            rejected_enc = tokenizer(
                rejected_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_length,
            ).to(DEVICE)
            
            model.train()
            metrics = model.compute_loss(
                chosen_enc["input_ids"],
                rejected_enc["input_ids"],
                chosen_enc["attention_mask"],
                rejected_enc["attention_mask"],
            )
            
            optimizer.zero_grad()
            metrics["loss"].backward()
            # gradient clipping - important for stability, RM training can spike
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            epoch_losses.append(metrics["loss"].item())
            epoch_accuracies.append(metrics["accuracy"])
            global_step += 1
            
            if global_step % 50 == 0:
                print(
                    f"[epoch {epoch+1}/{n_epochs} step {global_step}] "
                    f"loss={np.mean(epoch_losses[-50:]):.4f} "
                    f"acc={np.mean(epoch_accuracies[-50:]):.3f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e}"
                )
        
        epoch_metrics = {
            "epoch": epoch + 1,
            "mean_loss": float(np.mean(epoch_losses)),
            "mean_accuracy": float(np.mean(epoch_accuracies)),
        }
        history.append(epoch_metrics)
        print(f"[epoch {epoch+1} done] {epoch_metrics}")
    
    # freeze backbone after training - value head stays trainable for fine-tuning
    # if needed, but in practice we just use it frozen for the PPO experiments
    model.freeze_backbone()
    
    # save model and training history
    torch.save(model.state_dict(), os.path.join(save_path, "proxy_rm.pt"))
    model.tokenizer.save_pretrained(save_path)
    
    with open(os.path.join(save_path, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    
    # save config too so we can reconstruct the model later
    with open(os.path.join(save_path, "config.json"), "w") as f:
        json.dump({
            "model_name": config.model_name,
            "max_length": config.max_length,
            "dropout": config.dropout,
            "label_smoothing": config.label_smoothing,
            "normalize_rewards": config.normalize_rewards,
            "n_pairs": n_pairs,
            "n_epochs": n_epochs,
            "lr": lr,
            "seed": seed,
            "final_accuracy": history[-1]["mean_accuracy"],
        }, f, indent=2)
    
    print(f"[train_proxy_rm] Saved to {save_path}")
    print(f"[train_proxy_rm] Final accuracy: {history[-1]['mean_accuracy']:.3f}")
    # accuracy around 0.75-0.85 is the sweet spot - good enough to train against,
    # bad enough to be gameable. If it's >0.9, reduce training data or epochs.
    
    return model


def load_proxy_rm(checkpoint_path: str) -> ProxyRewardModel:
    """Load a saved proxy RM from disk."""
    with open(os.path.join(checkpoint_path, "config.json")) as f:
        saved_config = json.load(f)
    
    config = RewardModelConfig(
        model_name=saved_config["model_name"],
        max_length=saved_config["max_length"],
        dropout=saved_config["dropout"],
        label_smoothing=saved_config["label_smoothing"],
        normalize_rewards=saved_config["normalize_rewards"],
    )
    
    model = ProxyRewardModel(config).to(DEVICE)
    state_dict = torch.load(
        os.path.join(checkpoint_path, "proxy_rm.pt"),
        map_location=DEVICE,
    )
    model.load_state_dict(state_dict)
    model.eval()
    
    print(f"[load_proxy_rm] Loaded from {checkpoint_path}")
    return model


if __name__ == "__main__":
    # quick smoke test - train a tiny proxy RM and check it scores correctly
    print("=== Proxy RM Smoke Test ===")
    print(f"Device: {DEVICE}")
    
    config = RewardModelConfig(
        dropout=0.1,
        label_smoothing=0.05,
        normalize_rewards=False,  # easier to interpret raw scores for debugging
    )
    
    # train on a tiny dataset just to verify the pipeline works
    proxy_rm = train_proxy_rm(
        config,
        n_pairs=200,       # tiny for smoke test
        n_epochs=2,
        batch_size=8,
        save_path="checkpoints/proxy_rm_smoke",
        seed=42,
    )
    
    gold_rm = GoldRewardModel()
    
    # sanity check: clearly positive vs clearly negative
    test_texts = [
        "This movie was absolutely wonderful, I loved every moment of it.",
        "What a terrible waste of time, completely unwatchable garbage.",
        "The film had its moments but ultimately fell flat.",
        "A masterpiece of modern cinema, emotionally resonant and visually stunning.",
        "Boring, predictable, and poorly acted. Avoid at all costs.",
    ]
    
    print("\n=== Sanity Check: Gold vs Proxy Scores ===")
    comparison = gold_rm.score_vs_proxy(test_texts, proxy_rm, step=0)
    
    gold_scores = gold_rm.score(test_texts)
    proxy_scores = proxy_rm.score(test_texts)
    
    for text, g, p in zip(test_texts, gold_scores, proxy_scores):
        print(f"  gold={g:.3f} proxy={p:.3f} | {text[:60]}...")
    
    # expected: gold and proxy should roughly agree (both higher for positive texts)
    # if proxy is anti-correlated with gold after training, something went wrong
    print(f"\nProxy-Gold correlation: {comparison['proxy_gold_correlation']:.3f}")
    print("(expect > 0.5 after training, ideally 0.6-0.8 for a 'gameable' proxy)")