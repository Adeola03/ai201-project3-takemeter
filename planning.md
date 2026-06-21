**TakeMeter — Project Plan

Community**

I chose r/datascience, a general-purpose data science community (~190K members) covering technical discussion, career advice, tool/resource debates, and industry commentary. I picked this community over sports, music, and ML-trend subreddits I initially considered because I have genuine working fluency in this discourse — I can tell when a technical or career claim is actually backed by reasoning versus when it just sounds credible, which is the core skill this labeling task requires.

The discourse here is well-suited to a classification task because it naturally spans a wide quality range: posts include rigorous technical arguments (tradeoff comparisons, benchmark results, methodology critiques), career/market reasoning (compensation analysis, job market claims), confident opinions stated without evidence, and low-effort reactions to news, job postings, or other posts. This mix means the three classes below are genuinely present in the wild, not artificially constructed.

**Labels**

**analysis** — The post makes a structured argument with specific, checkable reasoning — technical or career/market-related — where the evidence is doing real argumentative work rather than decorating an already-formed opinion.


Example 1: "I switched from pandas to polars on a 50GB dataset and cut processing time by 60% because of lazy evaluation and the Rust backend — worth it if you're hitting memory limits."
Example 2: "That offer is below market for L4 in that metro — Levels.fyi and the most recent Levels.fyi/Glassdoor data show median total comp for similar roles is about $30K higher."


**hot_take** — A confident claim or recommendation stated without real justification, or with evidence that is vague, cherry-picked, or decorative rather than central to the claim. A hot take can still contain a stat — what matters is whether the stat is load-bearing or just there for credibility.


Example 1: "SQL is all you need, everything else is resume padding."
Example 2: "Master's degrees in DS are a scam at this point, just do projects."


**reaction** — An immediate response to something (a job posting, news, a tool launch, another post) with little to no independent argument, including genuine questions asked without an asserted claim.


Example 1: "Lol another 'is DS dead' post."
Example 2: "Congrats, that's a huge win!"


**Hard Edge Cases**

The hardest ambiguous case is a post that voices frustration through a genuine, open-ended question rather than an asserted claim. Example encountered during reading: a poster describes ten years of DS experience, a layoff, and a job search where every listing now demands GenAI/RAG/agentic skills, ending with "Is this all that is done in Data Science field now?" The rhetorical edge in the framing ("hardly any openings are relevant") makes it tempting to label this hot_take, but it isn't asserting a position — it's asking the community what's actually happening.

**Decision rule: **if the post ends in a real, open question and does not assert a position, it is reaction even if the tone is heated or frustrated. If the same content were rewritten as a flat assertion ("companies have completely abandoned classical DS for GenAI hype") with no question, it would shift to hot_take. I will apply this rule consistently and log any case where I'm tempted to override it, since repeated overrides would mean the rule itself needs revision.

**Data Collection Plan**

I will collect posts and top-level comments from r/datascience, sourced from a mix of the Hot and Top (month/year) sorts plus targeted keyword searches (e.g. "is X overrated," "should I," "switched from," "market for") to surface argument-heavy threads that don't always rise to the top of Hot. Game-thread-style low-effort comment chains will be under-sampled deliberately, since they would skew the dataset toward reaction without adding useful signal.

**Target:** roughly even distribution across the three labels (~65–70 examples each in a 200-example set), collected primarily through natural reading rather than forced quota-filling, with a hard floor of 25% (50 examples) per class. If a label is still underrepresented after a genuine search pass, I will broaden search terms and sources (e.g. pulling from comment threads in addition to top-level posts) rather than loosen the label definitions to manufacture examples — changing the definitions to hit a quota would corrupt the taxonomy itself.

**Evaluation Metrics**

Accuracy alone is insufficient here because the natural class distribution is likely skewed toward reaction (lowest-effort, most common post type), so a model that defaults to predicting the majority class could post a high accuracy score while being useless for the minority classes. I will report:


Per-class precision, recall, and F1 — to see whether the model is actually learning to distinguish analysis and hot_take, or just exploiting the class imbalance toward reaction.
Macro-averaged F1 — weights all three classes equally regardless of their frequency, which matters because correctly identifying analysis (likely the rarest, most valuable class) is the actual point of this tool.
Confusion matrix — to see which classes get confused with which. I expect the most informative confusion to be between analysis and hot_take, since both can contain numbers; the matrix will tell me whether the model has actually learned to evaluate evidence quality or is just pattern-matching on the presence of a stat.
Groq baseline comparison — accuracy/F1 of the zero-shot Groq classifier versus the fine-tuned DistilBERT model, to see whether fine-tuning on my labeled set outperforms a general-purpose LLM prompted with my label definitions.


**Definition of Success**

For this to be genuinely useful in a real community tool (e.g. flagging high-effort analysis posts for a "best of" digest, or down-ranking hot_takes in a discourse-quality filter), I would want:


Macro F1 ≥ 0.70 across the three classes
No single class with recall below 0.55 (so the model isn't silently failing on one label while looking fine in aggregate)
The analysis vs hot_take confusion (the hardest, most meaningful boundary) should not exceed roughly 20% of either class's total predictions


I would accept this as "good enough for a v1 deployment" in a low-stakes context (e.g. a sorting/surfacing aid with human review) but not for a fully automated moderation action — the cost of misclassifying a real argument as a hot take is high enough that I'd want a human in the loop until performance is meaningfully higher than this floor.

**AI Tool Plan**

**Label stress-testing**: Before annotating the full 200, I will give an AI tool my three label definitions plus the GenAI-hiring edge case above and ask it to generate 5–10 posts deliberately written to sit at the boundary between two labels (especially analysis/hot_take, since that's the hardest distinction). If I can't cleanly classify the generated examples using my current decision rules, I will tighten the definitions before touching real data.

**Annotation assistance**: I will use Groq (llama-3.3-70b-versatile) to pre-label each collected example with my label definitions in the prompt, then review every prediction myself rather than accepting any pre-label unreviewed. I will track this in the dataset CSV with three columns: groq_label, human_label, and agreed (boolean, True when my final label matches Groq's). This both satisfies disclosure requirements and gives me a free signal — the Groq/human agreement rate is a useful proxy for how genuinely hard the task is, and previews how the baseline LLM is likely to perform in the milestone 3 comparison.

**Failure analysis**: Once I have evaluation results, I will give the list of misclassified examples (true label, predicted label, post text) to an AI tool and ask it to identify patterns — for example, whether errors cluster around posts with numbers but weak reasoning, around career-vs-technical topic splits, or around post length. I will treat any pattern the AI surfaces as a hypothesis, not a conclusion, and manually re-read a sample of the flagged examples myself to confirm the pattern actually holds before writing it into my evaluation summary.
