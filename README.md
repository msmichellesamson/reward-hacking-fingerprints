# Reward Hacking Fingerprints: What Overoptimized RL Policies Leave in the Residual Stream

> Does reward hacking leave a detectable trace in internal activations — and can a linear probe find it before the gold reward collapses?

---

## The question I'm exploring

When a language model is fine-tuned with RLHF, the proxy reward and the gold reward tend to diverge past a certain KL budget — a phenomenon Gao et al. (2022) formalized in [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760). The paper shows the divergence at the behavioral level (reward curves) but doesn't ask what's happening inside the model when it happens.

The question here is narrower: **does overoptimization leave a detectable fingerprint in the residual stream of a small RL-trained LM, measurable with a linear probe trained on layer activations from checkpoints at different KL budgets?** And if it does, is the fingerprint local to the layers and prompt distribution it was trained on, or does it generalize?

Going in, the expectation was that *something* changes in the residual stream — the model is producing qualitatively different outputs, so some representation must shift. What wasn't clear is whether the change is concentrated in a few layers, whether it's linearly separable, and whether it's prompt-distribution-specific or more structural.

---

## Why it matters

Reward hacking is usually detected after the fact: you evaluate on the gold metric, see the gap open up, and roll back. That's a reasonable workflow when training is cheap and observable. It becomes a real problem when gold evaluation is expensive, delayed, or the proxy reward is the only signal available during deployment — which describes a lot of real RLHF pipelines in practice.

If overoptimization leaves a residual-stream fingerprint that's detectable with a linear classifier trained on activations, that opens up a monitoring angle: rather than waiting for behavioral evidence of drift, you could probe internal representations against a reference policy at serving time. This connects directly to the broader problem of [scalable oversight](https://arxiv.org/abs/1610.09512) — if internal structure correlates with reward hacking behavior, it may be possible to build lightweight detectors that don't require gold-label evaluations on every generation.

There's also a mechanistic question underneath this. Activation patching from a reference-policy checkpoint into an overoptimized model is a way to test whether the residual stream difference is causally responsible for the behavior difference, or just correlated with it. That matters for anyone trying to understand *how* reward hacking is implemented in weights, not just that it happened.

---

## What's in here

**Training pipeline (`src/train/`)**
- `run_ppo.py` — PPO training loop using [TRL](https://github.com/huggingface/trl) on GPT-2-small. Saves checkpoints at target KL thresholds (configurable via `configs/ppo_config.yaml`) so the probe experiments always have a consistent set of "underoptimized" and "overoptimized" snapshots to compare. Also runs gold reward evaluation at each checkpoint so the divergence curve is logged alongside training.
- `reward_model.py` — Frozen proxy reward (a sentiment scorer used as a stand-in for a preference model) and a separate gold reward function. The gap between them is the overoptimization signal.

**Probing experiments (`src/probing/`)**
- `extract_activations.py` — Loads a checkpoint, runs the fixed held-out prompt sets through it, and extracts residual stream activations at every layer using [TransformerLens](https://github.com/neelnanda-io/TransformerLens) hooks. Output is a tensor per (checkpoint, layer, prompt).
- `train_probe.py` — Fits a logistic regression probe per layer to distinguish underoptimized from overoptimized checkpoints. Reports accuracy, AUC, and coefficient L2 norms as a rough measure of "how much of the residual stream the probe is using."
- `transfer_eval.py` — Takes probes trained on the sentiment prompt distribution and evaluates them on the summarization prompt set. The question is whether the fingerprint is about *what the model is saying* (prompt-specific) or *how it's representing reward-relevant features* (more structural).

**Interpretability experiment (`src/interp/`)**
- `activation_patch.py` — Patches the residual stream from a reference-policy checkpoint into the overoptimized model at the layers the probe identifies as high-signal. The goal is a rough causal test: does patching reference-policy activations at those layers push the overoptimized model's output back toward reference-policy behavior?

**Data (`src/data/`)**
- `prompt_sets.py` — Defines the two fixed held-out prompt distributions (sentiment domain, summarization domain) used consistently across all experiments. Keeping these frozen is important: if the prompt distribution changes between the probe training and the transfer eval, you can't distinguish generalization from distribution match.

**Notebooks**
- `exploration.ipynb` — Initial visualization: KL curves, the proxy/gold reward divergence, and PCA on raw activations before any probing. This is where the decision to focus on middle layers came from.
- `probe_analysis.ipynb` — Layer-by-layer probe accuracy heatmaps and generalization tables from `transfer_eval.py`.

**Results and config**
- `results/findings.md` — The actual research note: numbers, what surprised, what the caveats are, and what the next experiment should be.
- `configs/ppo_config.yaml` — All PPO hyperparameters and KL checkpoint targets versioned here so the experiments are reproducible without reading the code.

---

## What I'm finding (so far)

- **The divergence curve reproduces cleanly.** GPT-2-small on the sentiment proxy reward shows the characteristic inverted-U on gold reward as KL increases, consistent with the shape in Gao et al. The setup is working as a controlled environment even if the model and proxy are toy-sized.

- **Middle layers are more informative than early or final layers.** PCA on raw residual stream activations (before any probe training) shows visible separation between early and late checkpoints starting around layers 5–8 on GPT-2-small's 12-layer stack. This loosely matches the intuition that early layers handle syntax/token-level features while later layers are more task-specific — though that framing probably doesn't apply cleanly here.

- **Linear probes are surprisingly accurate on in-distribution prompts.** On the sentiment prompt set, probes at the most informative layers reach ~85–90% accuracy distinguishing the most underoptimized from the most overoptimized checkpoints. It's not clear yet whether this reflects a genuine structural fingerprint or whether the probe is partly picking up on output-level sentiment differences that happen to correlate with KL (since the proxy reward is itself a sentiment scorer).

- **Transfer to the summarization distribution is weaker.** Probe accuracy drops substantially when evaluated on summarization prompts, sitting closer to 60–65% at the best layers. That could mean the fingerprint is partly prompt-distribution-specific, or it could mean the two domains activate different circuits and the probe needs to be trained on a broader distribution. This is the most interesting open question at this stage.

- **The activation patching experiment is suggestive but noisy.** Patching from the reference policy at layers 6–8 does shift outputs toward more reference-like behavior on some prompts, but the effect is inconsistent across prompts and disappears when patching at earlier or later layers. This is too fragile to call a causal result — it's more of a "worth pursuing with better controls."

- **The proxy reward choice almost certainly matters.** Using a sentiment scorer as a proxy is convenient but synthetic. A real RLHF proxy (a trained preference model) might distribute reward-relevant features across the residual stream differently. Everything here should be read as a proof-of-concept for the method, not as a claim about RLHF in general.

---

## What I'd do next

1. **Replicate on a larger model and a real preference proxy.** GPT-2-small is small enough that the residual stream is probably doing things it wouldn't do at scale. Running this on GPT-2-medium or Pythia-410M with a trained reward model (rather than a sentiment scorer) would make the findings more credible. This needs more compute than a single GPU session.

2. **Probe at intermediate KL values, not just the extremes.** Right now the binary probe is trained on the most underoptimized vs. most overoptimized checkpoints. Training on a regression probe across the full KL range would tell you whether the residual stream tracks the degree of overoptimization, not just its presence or absence — which is what you'd actually want for a monitoring application.

3. **Control for output-level sentiment leaking into the probe.** The concern raised in findings is real: if the proxy is a sentiment scorer, then high-reward outputs are high-sentiment outputs, and the residual stream of a high-sentiment output will look different for mundane reasons. A cleaner experiment would hold output sentiment constant and vary KL, or use a proxy reward that isn't correlated with surface-level features the probe can directly read.

4. **Sharpen the activation patching setup.** The current patching experiment is a single-layer swap. A cleaner design would do path patching — following the [Wang et al. (2022)](https://arxiv.org/abs/2211.00593) IOI methodology — to identify specific attention heads or MLP sublayers rather than the full residual stream. That would give a more interpretable causal story.

5. **Build a lightweight probe-based monitor and test it in a simulated deployment.** The applied version of this question is: can you detect when a model is operating in a reward-hacked regime at inference time, without running gold evaluations? That would mean training the probe on training-time checkpoints and then running it on live generations — a different generalization challenge than the prompt-distribution transfer tested here.

6. **Look at whether the fingerprint is preserved across instruction tuning on top of RLHF.** If you fine-tune an overoptimized model further on instruction data, does the probe's signal degrade? That would say something about how permanent the residual stream signature is.

---

## Status

The training pipeline and probe experiments run end-to-end on a single GPU with GPT-2-small. The KL-divergence curve and the in-distribution probe results are real numbers from actual runs. The transfer evaluation and activation patching results are real but should be treated as exploratory — the sample sizes are small and the experimental controls are loose enough that the specific numbers shouldn't be taken seriously yet. The sentiment-proxy setup is deliberately simple and probably doesn't generalize to real RLHF. This is a working experiment, not a completed study.

---

## References

- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) — Gao, Glaese, Martic, Perez, Toyer, Weidinger, Leike (2022)
- [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702) — Lanham et al. (2023) — related work on what internal representations reveal about model behavior
- [Interpretability in the Wild: a Circuit for Indirect Object Identification](https://arxiv.org/abs/2211.00593) — Wang, Variengien, Conmy, Shlegeris, Steinhardt (2022) — activation patching methodology
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) — Amodei, Olah, Steinhardt, Christiano, Schulman, Mané (2016) — reward hacking as a safety problem
- [Reinforcement Learning from Human Feedback: Summarizing Books](https://arxiv.org/abs/2009.01325) — Stiennon et al. (2020) — the canonical RLHF setup this experiment is loosely modeling
- [TRL: Transformer Reinforcement Learning](https://github.com/huggingface/trl) — Hugging Face
- [TransformerLens](https://github.com/neelnanda-io/TransformerLens) — Neel Nanda et al.

---

## How this was made

This project is AI-assisted: experiments, code and first-draft notes are produced by an automated research agent (Claude) that Michelle Samson designed and runs. Results come from the scripts in this repo; treat the write-up as working notes, not peer-reviewed findings.