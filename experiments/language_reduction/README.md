# Language Reduction

**Up**: [`experiments/CLAUDE.md`](../CLAUDE.md) · [`README.md`](../../README.md) · **Index**: [`FILES.md`](FILES.md) · **Ideas**: [`ideas/language_reduction.md`](../../ideas/language_reduction.md), [`ideas/language_reduction_continual_learning.md`](../../ideas/language_reduction_continual_learning.md) · **Operational rule**: [`CLAUDE.md`](CLAUDE.md) (use vocab-only mode only)

## Summary

This project started with a straightforward question: **can we simplify the data-generating process of natural language so that small models learn its core patterns more efficiently and scale faster?**

The short answer was **no — not with token-level reduction.** We did not succeed in simplifying the underlying data-generating process of language or reliably steepening its neural scaling exponent.

- **Context-dependent spectral denoising** initially looked like it made the scaling curve much steeper, but cleaner sweeps showed that effect was an artifact of small-data overfitting, invalid cross-corpus loss comparisons, and the denoiser imprinting its own co-occurrence patterns onto the statistics we were measuring. On clean dataset sizes, the empirical scaling exponent stayed essentially flat.
- **Context-independent vocabulary collapse ("vocab-only")** removed that statistical contamination and revealed a cleaner picture: even when you crush the entire vocabulary down to a couple hundred tokens (coarser than ASCII), the rate at which adding context reduces next-word uncertainty barely changes. Collapsing the vocabulary behaves like a **lossy observation channel**, not a simpler data-generating process — and because each token carries less information, empirical scaling actually gets *slower*, tracking theory cleanly.
- **What the setup *did* turn out to be good for** is studying **concept recovery and continual learning**. Deliberately collapsing specific words during pretraining gives a controlled way to test how a model represents missing concepts, how new tokens can be warm-initialized or fine-tuned back in, whether weight changes persist if the token is later deleted ("scaffolding"), and how sequential learning degrades earlier concepts.

---

## Motivation

Natural language mixes clean, high-frequency regularities (syntax, common analogies, semantic categories) with an enormous long tail of rare usages, idioms, and edge cases. Small language models spend much of their capacity absorbing that long tail. Meanwhile, synthetic toy domains (like modular arithmetic or formal grammars) are easy to analyze, but lack real semantic compositionality.

The original goal was to build a middle ground: a **statistically simplified version of real English** that keeps semantic compositionality while trimming long-tail complexity, without using a larger LLM to paraphrase the text (which would bake the teacher model's own inductive biases into the dataset).

To make "simpler to learn" falsifiable rather than subjective, we anchored the experiments in the scaling-law theory of Cagnetta et al. (2026). That framework predicts a model's data-scaling exponent directly from two measurable properties of a corpus:

- **Context-entropy decay (γ):** how quickly knowing more preceding tokens reduces uncertainty about the next token. Higher values mean context helps more rapidly.
- **Correlation decay (β):** how quickly statistical dependence between two tokens fades as they move farther apart in the sequence. Lower values mean long-range correlations persist farther.
- **Predicted data-scaling exponent (α_D = γ / 2β):** steeper values mean validation loss drops faster as training data grows.

Later, we noticed that removing or collapsing words during pretraining creates an unusually clean analog of **continual learning** (see [`ideas/language_reduction_continual_learning.md`](../../ideas/language_reduction_continual_learning.md)). When a word like "queen" is removed from pretraining, the model still learns "king", "man", "woman", and royalty contexts — so it holds the pieces of the concept without a dedicated word for it. That let us test how missing concepts live inside a model's activations and what happens when we reintroduce them.

---

## Experimental Approach

All experiments run on Modal using English web text from FineWeb-Edu tokenized with GPT-2 BPE, paired with small GPT-2 models trained across multiple dataset sizes.

### Two ways of reducing the corpus

Both methods are controlled by a single aggressiveness knob (**τ**, from zero for untouched text up to heavy reduction):

1. **Context-dependent spectral denoising (first approach, now deprecated for scaling work).** We compute multi-lag pointwise mutual information (PMI) matrices across the active vocabulary and extract their top singular directions. For every token occurrence in the corpus, we check how much of its co-occurrence with surrounding words is explained by those dominant directions. Contextually atypical occurrences are flagged and replaced with whichever candidate word best fits the dominant subspace around that position. *(Note: an early version used raw co-occurrence instead of PMI, which defaulted to replacing words with high-frequency function words like commas and "the"; switching to PMI fixed this so replacements were genuine content words.)*
2. **Vocab-only reduction (second approach, now the only recommended mode).** We pick a reduced vocabulary size so that the remaining rare tokens account for a target fraction of the corpus, then deterministically map every rare token to its single nearest neighbor in pretrained GPT-2 embedding space. This never looks at surrounding context and never consults co-occurrence matrices, which keeps the intervention cleanly separated from the statistics we measure afterward.

### Downstream concept-recovery and continual-learning probes

On models trained over reduced corpora, we ran five follow-up lines of experiments:

- **Embedding & contextual geometry:** Measuring analogy accuracy, word-similarity correlation, nearest-neighbor topical coherence, effective rank, and linear probes that try to guess which original word was collapsed from the model's hidden states.
- **Internal representation of missing concepts:** Training a Generative Latent Prior (GLP — a small flow-matching model of typical internal activations) on a reduced model and examining its off-manifold residuals at positions where a missing concept ("queen") belongs.
- **Concept recovery, scaffolding, and compression:** Fine-tuning a reduced model on short curricula containing missing words, testing whether learned knowledge survives if the new token's embedding is zeroed and its output logits suppressed, checking whether adding a concept reduces the description length (MDL) of related words like "king", and testing preference optimization (DPO) on matched original-vs-denoised pairs.
- **Warm initialization:** Testing whether a new token's weights can be initialized directly from activation geometry (contrastive centroids, embedding arithmetic, linear regression, gradient inversion, error signals, GLP residuals, or in-context priming) before fine-tuning.
- **Continual learning benchmark:** Recovering collapsed tokens into a clean vocab-only model both independently (across geography, generational, and gender domains) and sequentially (first six tokens in clustered vs. interleaved order, then scaling up to a hundred tokens) while tracking drift on earlier tokens.

---

## Results

### Part 1: Scaling Laws and the Data-Generating Process

#### Spectral denoising did not reliably change the scaling exponent

Our initial small sweep made spectral denoising look like a major win: at moderate denoising, the empirical scaling curve appeared much steeper, and both Cagnetta statistics shifted in the directions that predict steeper scaling. Four follow-up checks overturned that reading (detailed in [`STATUS.md`](STATUS.md) and [`experiments/scaling/RESULTS_COMPREHENSIVE_SCALING.md`](experiments/scaling/RESULTS_COMPREHENSIVE_SCALING.md)):

- **Small-data overfitting distorted the early fit.** The smallest dataset checkpoints were deeply overfit and evaluated too infrequently. Once we ran a denser seven-point sweep and fit only on the clean, non-overfit dataset range, the empirical scaling exponent stayed essentially uniform across all denoising strengths, even while the formula's predicted exponent climbed dramatically.
- **Lower loss across corpora is not faster learning.** Each model was evaluated on its own denoised validation set. Because denoising strips unpredictable token occurrences, it lowers the target distribution's entropy; comparing raw validation losses across different denoising strengths confounds an easier target with more efficient learning.
- **The denoiser fabricated the shifts in the measured statistics.** Spectral replacement explicitly optimizes replacements to maximize multi-lag co-occurrence. As a result, it mechanically inflated long-range correlations and local predictability, making the Cagnetta inputs move even when the underlying learning curve did not.
- **Capacity bottlenecks complicated the high-data end.** Training a larger model at the largest dataset size improved loss at every denoising level, with the biggest improvement on unmodified natural text. Because the small test model was parameter-limited at high data, subtle differences in intrinsic scaling at large scale remain partially obscured.

On the representation side, spectral denoising did not lobotomize the models: they preserved regular high-frequency morphological patterns (tense and plural analogies) and formed tighter, lower-dimensional topical neighborhoods than unmodified models, at the expense of distributional breadth, rarer semantic analogies, and correlation with human word-similarity judgments (see [`GEOMETRY_ANALYSIS.md`](GEOMETRY_ANALYSIS.md)). At the heaviest denoising level, the small model nearly reached the irreducible entropy floor of the simplified text.

#### Vocab-only reduction acts as a lossy observation channel, not a simpler DGP

Switching to context-independent vocabulary collapse eliminated the statistical entanglement and clarified what was really happening (see [`STATUS.md`](STATUS.md#vocab-only-addendum-2026-05-06) and [`experiments/vocab_only_geometry_eval/RESULTS.md`](experiments/vocab_only_geometry_eval/RESULTS.md)):

- **Context-entropy decay is nearly invariant.** Across a massive vocabulary compression — from over fifty thousand token types down to a couple hundred — the exponent governing how fast extra context reduces uncertainty barely moved. The hierarchical prediction structure of language appears to live largely in positional and sequential relationships rather than in the fine-grained identity of the surface tokens.
- **Correlation decay moves the opposite way from spectral denoising.** Under vocab-only collapse, correlations between tokens fade *faster* with distance (rather than slower), confirming that spectral denoising's apparent long-range structure was an artifact of the replacement objective.
- **Scaling tracks the theory — and gets slower.** With clean statistics, the Cagnetta formula again matched empirical behavior: both predicted and empirical scaling exponents decreased as the vocabulary shrank. Fewer distinct symbols deliver less information per position, so each unit of data buys slower progress, even though the model hits its lower entropy floor sooner.
- **Models compensate inside their layers.** Unlike spectral denoising, vocab-only collapse made static embeddings higher-dimensional and less concentrated, while intermediate layers compressed representations much more aggressively. Linear probes on final-layer hidden states could still identify which original collapsed word belonged in a slot far above chance purely from context, and as the vocabulary shrank, the model shifted away from local bigrams toward longer-range context.

#### Part 1: Key Numbers

*Model & data:* 2-layer, 4-head, 128-dim GPT-2 trained on FineWeb-Edu (capacity check: 4-layer, 256-dim GPT-2). Spectral clean scaling fits use four non-overfit dataset sizes (3M–100M tokens); vocab-only scaling fits are 3-point fits (1M–100M tokens) and carry no formal confidence intervals.

**Spectral denoising sweep** ([`RESULTS_COMPREHENSIVE_SCALING.md`](experiments/scaling/RESULTS_COMPREHENSIVE_SCALING.md), [`STATUS.md`](STATUS.md)):

| τ | β (corr. decay) | γ (entropy decay) | α_D predicted | α_D empirical (clean 4-pt) | 4L/256D gain at P=100M |
|---|---|---|---|---|---|
| 0.0 (original) | 0.929 | 0.509 | 0.274 | 0.295 ± 0.042 | −0.336 nats (7.1%) |
| 0.1 | 0.824 | 0.578 | 0.351 | 0.206 ± 0.264 | −0.215 nats (4.4%) |
| 0.3 | 0.739 | 0.738 | 0.499 | 0.278 ± 0.034 | −0.152 nats (3.2%) |
| 0.5 | 0.632 | 1.240 | 0.981 | 0.236 ± 0.131 | −0.099 nats (2.1%) |
| 0.7 | 0.432 | 0.878 | 1.017 | 0.369 ± 0.305 | −0.114 nats (2.6%) |

**Vocab-only sweep** ([`STATUS.md`](STATUS.md#vocab-only-addendum-2026-05-06), [`vocab_only_geometry_eval/RESULTS.md`](experiments/vocab_only_geometry_eval/RESULTS.md)):

| τ | Active vocab | β (corr. decay) | γ (entropy decay) | α_D predicted | α_D empirical (3-pt) | Analogy acc (P=100M) | Static → L2 eff. rank |
|---|---|---|---|---|---|---|---|
| 0.0 (original) | 50,257 | 0.929 | 0.509 | 0.274 | ~0.295 | 0.493 | 87.0 → 45.7 |
| 0.1 | 10,833 | 0.921 | 0.465 | 0.252 | 0.343 | 0.466 | 88.3 → 33.1 |
| 0.3 | 1,724 | 1.264 | 0.475 | 0.188 | 0.150 | 0.329 | 91.5 → 16.0 |
| 0.5 | 236 | 1.154 | 0.443 | 0.192 | 0.151 | 0.000 | 114.5 → 11.8 |

*(At P=100M on spectral τ=0.3 vs. τ=0.0: analogy accuracy was 0.397 vs. 0.466, nearest-neighbor coherence was 0.404 vs. 0.354, static effective rank was 78.6 vs. 86.9, and word-similarity Spearman correlation dropped from 0.181 to near zero. Under vocab-only, contextual linear probes recovered collapsed source words at 47%–78% accuracy across heterogeneous groups at τ=0.3 and 55%–71% at τ=0.5 against 12.5% chance; bigram share of next-token context gain fell from 71.6% at τ=0.3 to 53.9% at τ=0.5.)*

---

### Part 2: Concept Recovery, Scaffolding, and Continual Learning

Once we had models missing specific words, we used them to probe how new concepts are represented before learning, integrated during fine-tuning, and retained over time.

#### Missing concepts exist as diffuse compositional intersections

Before any recovery training, we trained a flow-matching GLP on activations of the spectral model missing "queen" ([`experiments/glp_residual_decomposition/RESULTS_RESIDUAL_DECOMPOSITION.md`](experiments/glp_residual_decomposition/RESULTS_RESIDUAL_DECOMPOSITION.md)). Projecting off-manifold residuals linearly through the unembedding head produced noise, consistent with semantic structure living nonlinearly. Comparing residuals across prompt families, however, showed that "queen" positions sit cleanly at the intersection of the model's existing gender and royalty subspaces — with individual prompts loading onto gender vs. royalty in proportions matching their wording — even though the signal is diffuse and weak in such a small model.

#### Fine-tuning integrates concepts structurally and leaves persistent weight changes, but does not compress related concepts

- **Path-dependent structural integration** ([`RESULTS_CONCEPT_RECOVERY.md`](RESULTS_CONCEPT_RECOVERY.md)): Fine-tuning a model missing "queen" on a small curriculum of queen-containing windows reorganized its neighborhood: "king" shifted more than any other word, "queen" gained semantically appropriate family neighbors, and the `king − man + woman` vector landed in a cleaner authority/female region than even the unmodified baseline model. Notably, "king" moved *away* from the baseline model's "king" — late integration found its own coherent geometry rather than converging to co-trained geometry.
- **Scaffolding persists after deleting the token** ([`RESULTS_SCAFFOLDING_PERSISTENCE.md`](RESULTS_SCAFFOLDING_PERSISTENCE.md)): After fine-tuning on "queen", we suppressed all female-royalty tokens from the output logits and zeroed their embedding rows entirely. On prompts about female rulers, the baseline model collapsed into repetition or predicted "man", whereas the fine-tuned model still generated royalty and authority concepts ("throne", "imperial family", "eldest daughter", "ruler") — with identical outputs whether the embedding was zeroed or not. The token acted as a temporary handle that reorganized attention and MLP weights, though at this small scale the model also noticeably memorized specific curriculum content (Japanese imperial family text).
- **No measurable compression (MDL reduction) on related concepts** ([`experiments/mdl/RESULTS_MDL_INVESTIGATION.md`](experiments/mdl/RESULTS_MDL_INVESTIGATION.md)): We tested whether giving the model "queen" makes "king" simpler to represent or easier to predict, using embedding complexity proxies, a paired fine-tuning control against a random curriculum, and a two-phase general consolidation test. All three came back negative: the random curriculum actually beat the queen curriculum on king-context loss, and no consolidation advantage appeared afterward. Structural integration of a new word did not automatically produce output-level compression of its neighbors.
- **Naive preference optimization (DPO) on denoiser pairs collapsed** ([`EXPERIMENT_SCAFFOLDING_RL.md`](EXPERIMENT_SCAFFOLDING_RL.md)): We tried using matched original-vs-denoised windows as DPO pairs to teach the model to prefer "queen" over its substitute. Because the denoiser's substitutes were statistical fillers rather than true semantic paraphrases, the post-SFT model already had 100% validation accuracy at step zero, causing DPO to over-optimize into garbage text.

#### Warm initialization works for detection, and tied weights unify input and output — but routing still needs training

We tested whether activation geometry could initialize a missing token's weights zero-shot ([`experiments/warm_init/RESULTS_WARM_INIT.md`](experiments/warm_init/RESULTS_WARM_INIT.md), [`RESULTS_WARM_INIT_PHASE2.md`](experiments/warm_init/RESULTS_WARM_INIT_PHASE2.md), [`RESULTS_GLP_EMBED_AND_ICL.md`](experiments/warm_init/RESULTS_GLP_EMBED_AND_ICL.md)):

- **Output detection is easy with a contrastive centroid.** Subtracting the mean final-layer activation on neutral prompts from the mean activation on queen-prediction prompts produced a zero-shot output vector that predicted "queen" near the top with zero false positives on control prompts, beating raw centroids (which fired everywhere) and embedding arithmetic (`king + gender_shift`, which stayed too close to "king").
- **Input participation broke on untied weights, and tied weights fixed the geometry.** In an untied model, the input embedding and output projection matrices had diverged into largely separate subspaces, so mapping between them (via regression, gradient inversion, or error signals) could not make the model process "queen" as input, and training only the single embedding row failed completely. Switching to tied weights made the contrastive centroid serve as both detector and embedding by construction — yet generation *still* looped ("Queen Queen Queen...") even after SFT, pointing to a routing/training-signal gap rather than an initialization gap.
- **GLP residuals and in-context priming did not beat the contrastive centroid.** An embedding-space GLP residual captured what was unusual about each individual prompt rather than a shared concept direction. Factorial in-context priming cleanly bound gender and royalty inside the model (confirming nearly orthogonal subspaces), but produced a semantic-field direction ("female royalty in general") rather than a token-specific direction ("queen").

#### Sequential continual learning on vocab-only models shows relational-first learning and gradual drift

Moving concept recovery onto clean vocab-only models (where we know exact collapse groups and fan-in) gave a proper continual learning benchmark ([`experiments/continual_learning/README.md`](experiments/continual_learning/README.md)). High collapse (τ=0.3) proved unsuitable because major concepts like "king" and "queen" merged into one bucket; gentler collapse (τ=0.1) preserved clean targets across three domains (geography, generational family terms, and gender):

- **Relational directions emerge before local neighborhoods.** Recovered tokens first learned the broad semantic axis separating them from their collapse target (for example, city-vs-country and grandparent-vs-parent directions aligned even more strongly than in the unmodified baseline), while their nearest neighbors were still mostly noise.
- **Emergence tracked contextual distinctiveness.** City-vs-country and generational directions emerged strongly; gender ("princess" from "Prince") did not emerge at this scale, likely because their surrounding contexts overlap heavily.
- **Sequential recovery degraded gradually, not catastrophically.** Chaining six recoveries (either clustered by domain or interleaved) left dimension emergence intact, with cross-domain training causing essentially zero drift and same-domain updates causing the main perturbations. Scaling up to a hundred sequential token recoveries showed smooth, monotonic erosion driven almost entirely by how many update rounds had passed afterward — not by how many words had originally collapsed onto a target. The mechanism looked like slow ambient parameter drift rather than semantic interference.

#### Part 2: Key Numbers

| Experiment | Metric / Comparison | Result | Source |
|---|---|---|---|
| GLP residual decomposition | Queen residual cosine to gender / royalty (vs. gender–royalty baseline) | +0.382 / +0.449 (vs. +0.250) | [`RESULTS_RESIDUAL_DECOMPOSITION.md`](experiments/glp_residual_decomposition/RESULTS_RESIDUAL_DECOMPOSITION.md) |
| Concept recovery (100K tok, 50 steps) | King shift (largest in vocab); tense / plural retention | −0.022 toward GT; tense 0.714 → 0.857, plural 0.733 → 0.667 | [`RESULTS_CONCEPT_RECOVERY.md`](RESULTS_CONCEPT_RECOVERY.md) |
| Local MDL (paired fine-tuning) | King-context loss drop: queen-ft vs. random-ft | −0.223 vs. −0.304 (random won; no consolidation gain) | [`RESULTS_MDL_INVESTIGATION.md`](experiments/mdl/RESULTS_MDL_INVESTIGATION.md) |
| Warm init (untied vs. tied contrastive) | Zero-shot queen rank & top-10 hits (control false positives) | Untied: rank 11.0, 9/12 (0/12); Tied: rank 57.8, 4/12 (0/12) | [`RESULTS_WARM_INIT.md`](experiments/warm_init/RESULTS_WARM_INIT.md), [`RESULTS_WARM_INIT_PHASE2.md`](experiments/warm_init/RESULTS_WARM_INIT_PHASE2.md) |
| Warm init (untied matrix divergence) | Linear regression R² from `lm_head` to `wte` | 0.27 | [`RESULTS_WARM_INIT_PHASE2.md`](experiments/warm_init/RESULTS_WARM_INIT_PHASE2.md) |
| Warm init alternatives (tied model) | Zero-shot top-10 hits; cosine to contrastive centroid | GLP residual: 0/12 (+0.241); ICL primed: 0/12 (+0.385) | [`RESULTS_GLP_EMBED_AND_ICL.md`](experiments/warm_init/RESULTS_GLP_EMBED_AND_ICL.md) |
| Continual learning (vocab-only τ=0.1) | Dimension alignment vs. unmodified ground truth | Geography +0.49 (vs. +0.32); Generational +0.61 (vs. +0.45); Gender +0.05 (vs. +0.17) | [`continual_learning/README.md`](experiments/continual_learning/README.md) |
| Sequential recovery (100 tokens) | Mean embedding stability at round 99; position vs. fan-in correlation | 0.977 (min 0.907); position r = −0.882, fan-in r = −0.134 (n.s.) | [`continual_learning/README.md`](experiments/continual_learning/README.md) |

---

## Load-Bearing Gotchas

- **Use vocab-only mode only** (see [`CLAUDE.md`](CLAUDE.md)). Spectral denoising alters conditional distributions using the same co-occurrence structure that scaling measurements read back, entangling the intervention with the measurement.
- **Never compare raw validation losses across different τ values.** Each τ defines a different target distribution with a different entropy floor. Only within-τ scaling shapes (or cross-evaluation on a shared validation set) are valid.
- **Watch both ends of the scaling curve.** On these 2-layer models, dataset sizes at or below 300K tokens are heavily overfit, and 100M tokens is parameter-limited.
- **Vocab-only τ=0.3 is too coarse for standard concept-recovery words.** At τ=0.3, words like "queen" collapse onto "King" alongside dozens of other tokens, destroying the clean analogy testbed; use τ=0.1 for concept recovery.
- **Untied weights split detection from input participation.** Warm-initializing a single concept vector only makes geometric sense when input and output embeddings are tied.

---

## Running the Pipeline & Data Layout

All heavy stages run on Modal via [`modal_app.py`](modal_app.py) against the shared `language-reduction-data` volume mounted at `/data`.

```bash
# Core vocab-only sweep (recommended mode)
modal run experiments/language_reduction/modal_app.py --stage tokenize
modal run experiments/language_reduction/modal_app.py --stage vocab-only-sweep --taus 0.1,0.3,0.5

# Vocab-only geometry & structure probes
modal run experiments/language_reduction/modal_app.py --stage vo-full --tau 0.3

# Continual learning benchmark (independent, 6-token sequential, 100-token scaled)
modal run experiments/language_reduction/modal_app.py --stage cl-batch --tau 0.1 --lr 3e-4
modal run experiments/language_reduction/modal_app.py --stage cl-dimensions --tau 0.1
modal run experiments/language_reduction/modal_app.py --stage cl-sequential --tau 0.1 --ordering clustered
modal run experiments/language_reduction/modal_app.py --stage cl-scaled --tau 0.1 --n-cl-tokens 100 --lr 3e-4

# Local smoke test on synthetic data (CPU)
python experiments/language_reduction/test_local.py
```

Modal volume layout (`/data/`):
- `tokens/` — 1B tokenized FineWeb-Edu tokens (100 shards × 10M tokens, GPT-2 BPE).
- `stats/`, `stats_denoised/`, `denoised/` — vocabulary maps, multi-lag covariance/PMI matrices, SVDs, and reduced shards.
- `models/` — trained GPT-2 checkpoints organized by reduction mode, τ, dataset size P, and tied/untied configuration.
- `continual_learning/` — per-round checkpoints and summaries for independent and sequential token recovery.
- `results/` — JSON outputs for scaling sweeps, geometry evals, GLP analyses, warm init, MDL tests, and scaffolding persistence.

---

## Sub-Experiments and Detailed Writeups

For full code listings, see [`FILES.md`](FILES.md). Key writeups in this folder:

- **Scaling & corpus statistics:** [`STATUS.md`](STATUS.md) (initial pipeline, spectral τ sweep, and vocab-only scaling addendum), [`experiments/scaling/RESULTS_COMPREHENSIVE_SCALING.md`](experiments/scaling/RESULTS_COMPREHENSIVE_SCALING.md) (7-point spectral sweep & parameter-limit check).
- **Geometry & probing:** [`GEOMETRY_ANALYSIS.md`](GEOMETRY_ANALYSIS.md) (spectral embedding & contextual geometry), [`experiments/vocab_only_geometry_eval/RESULTS.md`](experiments/vocab_only_geometry_eval/RESULTS.md) (vocab-only geometry, hidden-state disambiguation probes, cross-entropy decomposition).
- **Concept recovery, scaffolding & MDL:** [`RESULTS_CONCEPT_RECOVERY.md`](RESULTS_CONCEPT_RECOVERY.md), [`RESULTS_SCAFFOLDING_PERSISTENCE.md`](RESULTS_SCAFFOLDING_PERSISTENCE.md), [`EXPERIMENT_SCAFFOLDING_RL.md`](EXPERIMENT_SCAFFOLDING_RL.md) (includes DPO collapse results), [`experiments/mdl/RESULTS_MDL_INVESTIGATION.md`](experiments/mdl/RESULTS_MDL_INVESTIGATION.md).
- **GLP & warm initialization:** [`experiments/glp_residual_decomposition/RESULTS_RESIDUAL_DECOMPOSITION.md`](experiments/glp_residual_decomposition/RESULTS_RESIDUAL_DECOMPOSITION.md), [`experiments/warm_init/RESULTS_WARM_INIT.md`](experiments/warm_init/RESULTS_WARM_INIT.md), [`experiments/warm_init/RESULTS_WARM_INIT_PHASE2.md`](experiments/warm_init/RESULTS_WARM_INIT_PHASE2.md), [`experiments/warm_init/RESULTS_GLP_EMBED_AND_ICL.md`](experiments/warm_init/RESULTS_GLP_EMBED_AND_ICL.md).
- **Continual learning benchmark:** [`experiments/continual_learning/README.md`](experiments/continual_learning/README.md).

---

## Open Questions

- **Unconfounded large-model scaling:** The comprehensive scaling sweep was parameter-limited at high data, and its cross-τ evaluation (scoring models on a shared held-out corpus) was never run. Vocab-only scaling also rests on 3-point fits and has not yet been tested at extreme τ=0.7.
- **Training signal for routing new tokens:** Contrastive centroids on tied weights solve zero-shot detection, and SFT integrates tokens into weights, but neither produces clean routing without loops or local MDL compression. Testing genuine paraphrase-based preference pairs (rather than statistical denoiser fillers) remains open.
- **Neighborhood crystallization and scale:** All concept-recovery and continual-learning runs used toy 2-layer models where recovered tokens learned relational directions before forming clean local neighborhoods. How those dynamics change at larger model scale — or whether sequential recovery ever hits a sharp forgetting transition beyond a hundred tokens — is untested.
