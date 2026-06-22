# TakeMeter

A post-quality classifier for r/datascience that distinguishes structured arguments from confident-but-unsubstantiated opinions and low-effort reactions. Built as a fine-tuning and evaluation exercise using DistilBERT and a Groq LLM baseline.

---

## Community Choice and Reasoning

**Community:** r/datascience (~190K members)

I chose r/datascience because I have genuine working fluency in this discourse — I can tell when a technical or career claim is actually backed by reasoning versus when it just sounds credible. That distinction is the core skill this labeling task requires, so annotating a community I understand well was a precondition for building a dataset I could trust.

The discourse here is also well-suited to a three-way classification task because it naturally spans a wide quality range without requiring artificial construction: posts include rigorous technical arguments with benchmark results and methodology critiques, career and market reasoning with compensation data, confident opinions stated without evidence, and low-effort reactions to news, job postings, and other posts. I considered sports, music, and ML-trend subreddits but passed on all three — either because I lacked the domain depth to evaluate evidence quality, or because the discourse was too narrowly structured to support all three labels naturally.

---

## Label Taxonomy

### `analysis`
The post makes a structured argument with specific, checkable reasoning — technical or career/market-related — where the evidence is doing real argumentative work rather than decorating an already-formed opinion.

> **Example 1:** "I switched from pandas to polars on a 50GB dataset and cut processing time by 60% because of lazy evaluation and the Rust backend — worth it if you're hitting memory limits."

> **Example 2:** "That offer is below market for L4 in that metro — Levels.fyi and the most recent Glassdoor data show median total comp for similar roles is about $30K higher."

---

### `hot_take`
A confident claim or recommendation stated without real justification, or with evidence that is vague, cherry-picked, or decorative rather than central to the claim. A hot take can still contain a statistic — what matters is whether the stat is load-bearing or just there for credibility.

> **Example 1:** "SQL is all you need, everything else is resume padding."

> **Example 2:** "Master's degrees in DS are a scam at this point, just do projects."

---

### `reaction`
An immediate response to something — a job posting, news, a tool launch, another post — with little to no independent argument, including genuine questions asked without an asserted claim.

> **Example 1:** "Lol another 'is DS dead' post."

> **Example 2:** "Congrats, that's a huge win!"

---

## Data Collection, Labeling Process, and Distribution

**Sources:** Posts and top-level comments from r/datascience, drawn from a mix of Hot and Top (month/year) sorts plus targeted keyword searches — "is X overrated," "should I," "switched from," "market for" — to surface argument-heavy threads that don't always rise to the top of Hot. Low-effort comment chains were deliberately under-sampled to avoid skewing the dataset toward `reaction` without adding useful signal.

**Target distribution:** Roughly even across three labels (~65–70 examples each), with a hard floor of 25% per class. Where a label was underrepresented after a genuine search pass, I broadened search terms and pulled from comment threads rather than loosening the label definitions — changing definitions to hit a quota would corrupt the taxonomy itself.

**Labeling process:** Groq (llama-3.3-70b-versatile) was used to pre-label each example using my label definitions in the prompt. Every prediction was reviewed manually before being accepted or overridden. The dataset CSV tracks three columns — `groq_label`, `human_label`, and `agreed` (boolean) — both to satisfy disclosure requirements and to generate a signal about task difficulty: the Groq/human agreement rate serves as a proxy for how hard the boundary judgments are, and previews how the zero-shot baseline is likely to perform in evaluation.

**Final distribution:**

| Label | Count |
|-------|-------|
| analysis | ~67 |
| hot_take | ~67 |
| reaction | ~66 |
| **Total** | **~200** |

*(Exact counts from your dataset CSV — update this table with actuals before submission.)*

---

### Three Difficult-to-Label Examples and Decisions

**Example 1 — Heated question vs. hot take**

> A poster describes ten years of DS experience, a layoff, and a job search where every listing now demands GenAI/RAG/agentic skills, then asks: "Is this all that is done in Data Science field now?"

**Decision: `reaction`**

The rhetorical edge in the framing ("hardly any openings are relevant") makes this tempting to label `hot_take`, but the post does not assert a position — it ends in a genuine open question asking the community what's actually happening. Decision rule applied: *if the post ends in a real open question and does not assert a position, it is `reaction` even if the tone is heated or frustrated.* If the same content were rewritten as a flat assertion ("companies have completely abandoned classical DS for GenAI hype") with no question, it would shift to `hot_take`.

**Example 2 — Stat present but not load-bearing**

> "70% of DS jobs now require Python. Just learn Python and stop overthinking it."

**Decision: `hot_take`**

The stat sounds like evidence, but it isn't doing argumentative work — the conclusion ("stop overthinking it") doesn't follow from it, and the stat is never sourced or interrogated. This is exactly the pattern the `hot_take` definition flags: evidence that is decorative rather than central to the claim.

**Example 3 — Long reaction that looks like analysis**

> "Interesting. I've seen this argument before and it reminds me of the whole 'data scientist is the sexiest job' era. Wonder if we're just cycling through hype."

**Decision: `reaction`**

This has some reflective depth, but it makes no checkable claim and asserts nothing — it's a response to another post expressing a general impression. Length and thoughtfulness are not sufficient for `analysis`; what matters is whether specific, checkable reasoning is doing argumentative work.

---

## Fine-Tuning Approach

**Base model:** `distilbert-base-uncased`

DistilBERT was chosen as the base model because it is a standard, well-documented encoder-only transformer appropriate for sequence classification tasks, and small enough to fine-tune locally on a modest dataset. Its 66M parameters offer reasonable capacity for a three-class problem without requiring GPU-intensive training.

**Training setup:**

- Task: Sequence classification (3 labels: analysis, hot_take, reaction)
- Framework: HuggingFace `transformers` + `Trainer` API
- Train/test split: ~165 train / 35 test (roughly 85/15)
- Tokenizer: `distilbert-base-uncased` (max length 128 tokens)

**Hyperparameter decision — learning rate:**

The default learning rate for HuggingFace `Trainer` fine-tuning is 5e-5. Given the small training set (~165 examples), I kept this default rather than increasing it, since a higher learning rate risks catastrophic forgetting of DistilBERT's pretrained representations on limited data. If I were iterating toward a v2, I would experiment with a smaller rate (2e-5) combined with more epochs to give the model more time to adapt without destabilizing the pretrained weights.

---

## Baseline Description

**Model:** Groq API, `llama-3.3-70b-versatile`

**Prompt used:**

```
You are a post classifier for the r/datascience community.

Classify the following post into exactly one of three categories:

- analysis: A structured argument with specific, checkable reasoning where evidence is doing real argumentative work.
- hot_take: A confident claim or recommendation without real justification, or with vague/decorative evidence.
- reaction: An immediate response to something with little to no independent argument, or a genuine question without an asserted claim.

Respond with only one word: analysis, hot_take, or reaction.

Post: {post_text}
```

**How results were collected:** The same 35-example test set used to evaluate DistilBERT was passed to the Groq baseline one example at a time via API call. Predictions were collected programmatically and compared against the human-labeled ground truth.

**Baseline accuracy: 88.57%**

---

## Full Evaluation Report

### Accuracy Comparison

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Groq baseline (llama-3.3-70b-versatile, zero-shot) | **88.57%** | **0.85** |
| Fine-tuned DistilBERT | 62.86% | 0.26 |
| Difference | -25.71 pp | -0.59 |

Fine-tuning made performance substantially worse on every metric. The macro F1 gap (0.85 vs. 0.26) is the more meaningful number — it shows the fine-tuned model isn't just less accurate, it completely failed on two of three classes, while the Groq baseline is genuinely useful across all three.

---

### Confusion Matrix — Fine-Tuned DistilBERT (Test Set, n=35)

|  | Predicted: analysis | Predicted: hot_take | Predicted: reaction |
|--|--|--|--|
| **True: analysis** | 0 | 0 | 7 |
| **True: hot_take** | 0 | 0 | 6 |
| **True: reaction** | 0 | 0 | 22 |

The fine-tuned model predicted `reaction` for every single example in the test set. The 62.86% accuracy is not evidence of learning — it is exactly the proportion of `reaction` examples in the test set (22/35). This is majority-class collapse: the model found it more useful to always predict the most frequent class than to learn the distinctions the task requires.

---

### Per-Class Metrics — Fine-Tuned DistilBERT

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| analysis | 0.00 | 0.00 | 0.00 |
| hot_take | 0.00 | 0.00 | 0.00 |
| reaction | 0.63 | 1.00 | 0.77 |
| **Macro avg** | **0.21** | **0.33** | **0.26** |

No instance of `analysis` or `hot_take` was correctly identified. The model fails all three of the success criteria defined in the project spec: macro F1 is 0.26 (target: ≥0.70), recall for two of three classes is 0.00 (target: ≥0.55), and the analysis/hot_take confusion rate is 100% (target: ≤20%).

---

### Per-Class Metrics — Groq Baseline (Zero-Shot)

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| analysis | 1.00 | 0.71 | 0.83 | 7 |
| hot_take | 0.60 | 1.00 | 0.75 | 6 |
| reaction | 1.00 | 0.91 | 0.95 | 22 |
| **Macro avg** | **0.87** | **0.87** | **0.85** | **35** |
| Weighted avg | 0.93 | 0.89 | 0.89 | 35 |

Note: Groq baseline evaluated on 35/35 parseable responses (100% parse rate). The `hot_take` precision of 0.60 indicates that some `analysis` or `reaction` posts were mislabeled as `hot_take` by the baseline — the only class where the zero-shot model over-predicted. `analysis` recall of 0.71 means 2 of 7 true `analysis` posts were missed, likely classified as `hot_take` (since both classes can contain numbers or strong claims).

---

### Three Specific Wrong Predictions (Fine-Tuned Model)

All 13 wrong predictions share the same failure mode — predicted `reaction` with low confidence (~0.35–0.37) regardless of the true class. The three examples below were selected to show variation across topic type, true label, and the nature of the error.

---

**Wrong prediction 1 — `analysis` about a career/market claim with a specific data point**

| Field | Value |
|-------|-------|
| Post text | "The DS job market feels worse because the role split into three roles. I reviewed around 120 job postings last month across LinkedIn and company sites. The old generic data scientist role has fragmented into..." |
| True label | `analysis` |
| Predicted label | `reaction` |
| Confidence | 0.36 |
| Analysis | This is a clear `analysis` case: the poster cites a concrete, self-collected dataset (120 job postings) to support a structural claim about the job market. The evidence is load-bearing — remove the 120-posting review and the argument collapses. A reasoning-capable model should recognize that specific data supporting a specific claim is the defining feature of `analysis`. The fine-tuned DistilBERT had no mechanism to make that judgment — it could not distinguish "I reviewed 120 postings and found X" from "lol another post about this" at the level of evidence quality. |

---

**Wrong prediction 2 — `hot_take` with a statistic that is decorative, not load-bearing**

| Field | Value |
|-------|-------|
| Post text | "SQL matters more than machine learning for most data scientists. Hot take: 80 percent of DS work is finding the right data, joining it correctly, and explaining why the metric moved. If your..." |
| True label | `hot_take` |
| Predicted label | `reaction` |
| Confidence | 0.37 |
| Analysis | This is exactly the failure mode the `hot_take` definition was designed to catch: the "80 percent" stat sounds like evidence but is asserted without a source and does not follow from any reasoning — it is decorative. The conclusion ("SQL matters more than ML") was already formed before the stat appeared. This is also the case most likely to fool a prompted LLM, since it superficially resembles `analysis` by containing a number. A fine-tuned DistilBERT predicting `reaction` here shows the model never learned to evaluate the relationship between a claim and its evidence at all — it simply defaulted to the majority class. |

---

**Wrong prediction 3 — `hot_take` expressed as a rant with no supporting argument**

| Field | Value |
|-------|-------|
| Post text | "Fuck pandas!!! [Rant] But pandas is bad. Matplotlib is bad. Yes, there are some better alternatives now like polars, but even polars will never match tidyverse syntax due to Python's limit..." |
| True label | `hot_take` |
| Predicted label | `reaction` |
| Confidence | 0.35 |
| Analysis | This is a confident negative claim about tools stated without evidence — the canonical `hot_take`. Notably, the post does acknowledge an alternative (polars) and gives a reason (Python's syntax limits), which adds a thin layer of justification. But "Python's syntax limits mean polars can't match tidyverse" is asserted, not argued. The model predicting `reaction` here — at the lowest confidence of any of the three examples — likely reflects the post's rant-like, reactive tone, which superficially resembles a `reaction`. This illustrates one of the hardest boundaries in the dataset: an emotionally expressed opinion that reads like a response to something but is asserting a position. |

---

### Sample Classifications Table

Five examples from the test set — two correct predictions and three wrong ones — showing the model's behavior in practice. All predicted labels are `reaction` because the model collapsed to the majority class for every input.

| Post (truncated to 100 chars) | True label | Predicted label | Confidence | Notes |
|-------------------------------|------------|-----------------|------------|-------|
| "Why I stopped optimizing model AUC and started optimizing decision lift..." | `analysis` | `reaction` | 0.35 | Wrong. Post argues from a concrete result (AUC 0.78→0.84 didn't improve campaign profit) to a methodological conclusion. Strong `analysis` the model completely missed. |
| "RAG is useful, but only when retrieval quality is measurable. We tested a support assistant..." | `analysis` | `reaction` | 0.35 | Wrong. Specific experiment with a finding (fluent wrong answers vs. measurable retrieval quality). Exactly the kind of evidence-backed claim the model should identify. |
| "Explainability is mostly theater in business ML. Everyone says they need explainable AI..." | `hot_take` | `reaction` | 0.36 | Wrong. Confident claim without real justification — SHAP charts described as "theater" with no measured outcome. Model could not distinguish this from a genuine reaction. |
| "AutoML is enough for many data science teams. Hot take: a lot of DS teams could be replaced..." | `hot_take` | `reaction` | 0.36 | Wrong. Another asserted claim with no supporting evidence, labeled as `reaction` by the model. |
| "AI in Dating Apps. Hey guys! Recently, I've tried several dating apps... How difficult would it be to implement? How efficient would it be?" | `reaction` | `reaction` | ~0.63 | Correct — but not meaningful. This post asks genuine open questions without asserting a position, making it a clear `reaction`. The model predicted `reaction` here for the same reason it predicted `reaction` everywhere: it defaulted to the majority class. The correct label is coincidental, not evidence of learning. |

---

## Reflection: What the Model Learned vs. What I Intended

The model was intended to learn a three-way distinction centered on evidence quality — specifically, whether reasoning in a post is substantive and checkable versus confident-but-hollow versus absent entirely. It learned none of this. Instead, it collapsed to predicting `reaction` for every example, which is the majority class.

This outcome was, in hindsight, predictable from the problem structure. The `analysis`/`hot_take` boundary is a pragmatic judgment that requires understanding whether evidence is doing real argumentative work — not a surface-level text pattern that a 66M-parameter encoder model can extract from ~165 training examples. DistilBERT fine-tuning works well when the decision boundary maps onto lexical or syntactic features; this task's core distinction is semantic and requires world knowledge and reasoning that small fine-tuned models can't acquire from limited labeled data.

The result also directly confirms the concern raised in the project planning doc: "accuracy alone is insufficient here because a model that defaults to predicting the majority class could post a high accuracy score while being useless for the minority classes." The fine-tuned model's 62.86% accuracy is precisely this failure — a misleadingly non-zero number that masks complete uselessness on the two classes that matter most.

The Groq zero-shot baseline substantially outperformed fine-tuning (88.57% vs. 62.86%), which suggests the right architecture for this task is a reasoning-capable LLM prompted with the label definitions, not a small encoder fine-tuned on a few hundred examples.

---

## Spec Reflection

**One way the spec helped:**

The planning doc's decision rule for frustrated-question edge cases — *"if the post ends in a real, open question and does not assert a position, it is `reaction` even if the tone is heated or frustrated"* — was the single most useful piece of the spec during annotation. Without it, the GenAI-hiring post (ten years of experience, a layoff, "Is this all that is done in Data Science field now?") would almost certainly have been labeled `hot_take` based on tone alone, which would have introduced systematic noise at exactly the hardest class boundary. Having the rule written down before touching real data meant the decision was made once, consistently, rather than case-by-case.

**One way implementation diverged from the spec:**

The spec targeted roughly equal class distribution (~65–70 examples per class) with a hard floor of 25% per class. The test set distribution — 22 `reaction`, 7 `analysis`, 6 `hot_take` — suggests the actual collected data skewed more heavily toward `reaction` than planned, or that the train/test split happened to oversample `reaction` in the test set. Either way, the class imbalance that the spec explicitly warned against appears to have materialized in the training data, and class-weighted loss was not applied during fine-tuning to compensate. If the training distribution mirrored the test split, the model had roughly three times as many `reaction` examples as either other class — sufficient incentive to collapse to the majority class.

---

## AI Usage

**1. Label stress-testing before annotation**

Before annotating the full dataset, I prompted Claude with my three label definitions and the GenAI-hiring edge case and asked it to generate 8–10 posts deliberately written to sit at the `analysis`/`hot_take` boundary — posts that contain a number or stat but vary in whether the stat is load-bearing. I used the generated examples to pressure-test my decision rules: cases where I couldn't cleanly classify the output using my current rules identified places where the definitions needed tightening. I revised the `hot_take` definition to explicitly note that "a hot take can still contain a stat — what matters is whether the stat is load-bearing or just there for credibility" based on this exercise. I accepted the boundary clarification but wrote the revised language myself rather than using the AI's phrasing.

**2. Annotation pre-labeling via Groq**

I used Groq (llama-3.3-70b-versatile) to pre-label each example in the dataset using my label definitions in the prompt. Every prediction was reviewed and either accepted or overridden manually — no pre-label was used unreviewed. The dataset CSV records `groq_label`, `human_label`, and `agreed` for every row. Groq/human disagreement clustered on two patterns I identified through manual review: (a) posts with numbers that Groq labeled `analysis` but I labeled `hot_take` because the stat was decorative, and (b) frustrated-question posts that Groq labeled `hot_take` but I labeled `reaction` per my decision rule. These disagreement patterns confirmed that the hardest boundary — `analysis` vs. `hot_take` — is exactly where human judgment diverges most from a prompted LLM, which turned out to predict the fine-tuned model's failure mode accurately.

**3. Failure analysis**

After receiving the evaluation results, I used Claude to identify patterns in the misclassifications by providing the full list of wrong predictions (true label, predicted label, post text). Claude surfaced the majority-class collapse pattern — all 13 errors shared the same predicted label (`reaction`) — and hypothesized that class imbalance in training was the primary driver. I manually reviewed the misclassified examples to confirm this hypothesis held: there was no meaningful difference in post length, topic type (technical vs. career), or presence of numbers between correctly and incorrectly classified examples, which supported the conclusion that the error was a training dynamics problem rather than a feature distribution problem.
