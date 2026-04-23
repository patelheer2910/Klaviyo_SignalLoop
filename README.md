# Signal Loop

A Klaviyo-flavored campaign generator that improves with every rating, without a single fine-tune.

## Why this project exists

Most AI campaign tools plateau within the first ten minutes of use. You write a goal, receive a competent but generic email, and the thumbs-up button at the bottom does nothing visible. A hundred clicks later, the next campaign is still generic. The feedback loop is decorative.

That gap is the entire opportunity. If a user is giving the system feedback, the system should change. Not in the next quarterly fine-tune, but on the next request.

The reflexive answer across the industry is to fine-tune on preference data. Fine-tuning, however, is expensive, opaque, slow to iterate on, and badly matched to the actual problem. The problem with marketing copy is not that the base model cannot write. The problem is that "good" is defined by brand voice, which varies per account and drifts over time. Updating weights to capture that signal is the wrong tool. What you actually need is a memory that remembers what you told it yesterday.

Signal Loop was built in two days to test the simpler thesis: turn every rating into a retrievable signal, and let the next generation be shaped by what the user said last time. No weight updates. No training job. Just a database row that moves the next prompt. This repository is the result.

## The thesis

For any generator where "correct" is a function of voice, tone, or taste that varies per user or per brand, a retrieval-backed feedback loop beats fine-tuning on every axis that matters to a product team:

1. Fine-tuning bakes preferences into weights that cannot be read, edited, or deleted.
2. Fine-tuning breaks when preferences drift, and preferences always drift.
3. Fine-tuning requires a data pipeline most teams do not have.
4. A retrieval loop ships with explainability for free. Every output arrives with the examples it was conditioned on.

For marketing copy in particular, the trade is decisive. The brand voice of a skincare DTC, an enterprise B2B platform, and a small-batch coffee roaster are three different languages. The system should be able to onboard a new brand by loading a different corpus of ratings, not by running a retraining job.

## What it does

The user enters a campaign goal (for example, "win back customers who have not purchased in 90 days"). The system then:

1. Retrieves the most semantically similar past generations from its memory, split into two pools. The high-rated pool becomes "do this." The low-rated pool becomes "avoid this."
2. Generates a draft with both pools injected into the prompt as positive and negative examples.
3. Critiques the draft against rules derived from the low-rated pool, then revises.
4. Returns the campaign alongside a transparency panel showing exactly which past examples shaped it.

The user then rates the result on a 1 to 5 scale, per component (segment, subject lines, body, overall). That rating lands in the signal store. The next similar request is steered by it.

Outputs are Klaviyo-shaped by design: filter-logic segment definitions, three A/B/C subject line variants with merge tag syntax (`{{ first_name|default:"there" }}`), preview text, body copy, and a send-time recommendation. The result is realistic enough to paste directly into the Klaviyo console.

## Architecture

```
   user goal
       |
       v
+--------------+    sentence-transformers (all-MiniLM-L6-v2)
|  retriever   | ... top-k similar, avg rating >= 4.0   +
|              | ... top-k similar, avg rating <= 2.5   |
+--------------+                                        |
       |                                                |
       v                                                |
+--------------+    prompt with positive examples,      |
|  generator   | ... negative anti-examples,            |
|              | ... rules extracted from past ratings  |
+--------------+                                        |
       |                                                |
       v                                                |
+--------------+    second LLM pass: self-critique      |
|   critique   | ... against rules, revise              |
+--------------+                                        |
       |                                                |
       v                                                |
   campaign ...> user rates 1 to 5 per component .......+
                        signal store (SQLite)
```

The entire system below the LLM is roughly 600 lines of Python. Claude handles generation, critique, and judging. A sentence-transformer handles retrieval. If `sentence-transformers` is not installed, a deterministic hashed bag-of-words fallback activates automatically, so the demo never breaks on install.

## How the system is evaluated

User ratings, taken alone, are a circular metric. Users rate what they asked for, selection effects drift, and a chart showing rising average rating proves very little about whether the system has actually improved.

The credible metric is a held-out evaluation set that the user never interacts with. `data/eval_set.json` contains ten goals that never appear in the UI. The evaluation harness runs each goal twice: once as a zero-shot baseline (loop disabled) and once with the full loop active (retrieval plus critique). Both outputs are scored by an LLM-as-judge on three dimensions: specificity, brand fit, and actionability.

Results from a local verification run using the mock LLM:

| Dimension      | Before loop | After loop | Delta  |
| -------------- | ----------- | ---------- | ------ |
| Specificity    | 4.30        | 5.00       | +0.70  |
| Brand fit      | 4.00        | 4.80       | +0.80  |
| Actionability  | 4.60        | 5.00       | +0.40  |

A caveat worth stating: the mock judge scores partly on structural signals (merge tag presence, segment definition presence, and similar). The loop "wins" partly by construction. With a real Claude judge the delta will compress, but specificity and brand fit should remain positive. Running the full evaluation against real Claude is a one-line environment flip.

## Project layout

```
.
|-- app.py                      # Streamlit UI (single page)
|-- core/
|   |-- store.py                # SQLite signal store
|   |-- llm.py                  # Claude wrapper plus deterministic mock
|   |-- retriever.py            # Positive and negative pool retrieval
|   |-- generator.py            # Prompt construction and critique loop
|   +-- eval.py                 # Held-out evaluation and LLM-as-judge
|-- data/
|   |-- seeds.json              # 14 pre-rated Klaviyo campaigns (10 strong, 4 weak)
|   +-- eval_set.json           # 10 held-out goals
|-- scripts/
|   +-- seed_db.py              # Idempotent DB seeding
|-- requirements.txt
|-- .env.example
+-- README.md
```

## Running it

```powershell
cd C:\Users\patel\Klaviyo_SignalLoop
pip install -r requirements.txt
copy .env.example .env
python -m scripts.seed_db --reset
streamlit run app.py
```

The default `.env` runs in mock-LLM mode so the full demo is reviewable at zero API cost. To switch to the live Claude path:

```
MOCK_LLM=false
ANTHROPIC_API_KEY=sk-ant-...
```

The first run downloads the sentence-transformer model (approximately 80 MB). Environments that cannot or should not download it can uninstall `sentence-transformers`, at which point the retriever silently falls back to a hashed bag-of-words representation. The synonym handling is weaker, but the loop still runs end-to-end.

## Design choices worth surfacing

**SQLite, not a vector database.** The realistic corpus size for a single Klaviyo workspace is in the hundreds, not the millions. SQLite with in-memory embeddings is faster to ship, simpler to demo, and swappable behind a single file (`core/retriever.py`) when scale actually demands it.

**Sentence-transformers, not TF-IDF.** Marketing goals are paraphrase-heavy. "Win back lapsed customers" and "re-engage inactive subscribers" are the same intent in two vocabularies. TF-IDF misses the synonym, at which point the loop silently produces a mediocre output without signaling why.

**A dedicated critique pass, not just richer few-shot prompting.** Negative few-shot examples are noisy. Models occasionally imitate the bad example rather than avoiding it. A second pass that states the rule explicitly (for instance, "do not use hype phrasing such as 'Don't miss out!'") is significantly more reliable than trusting the model to generalize from an anti-example.

**No fine-tuning, deliberately.** The goal is for every preference signal to live in a database row that can be read, edited, and deleted. The moment product behavior depends on opaque weights, debugging becomes archaeology.

## What I would build next

1. **Per-brand signal partitions.** The current corpus is shared. In a real deployment, every Klaviyo account is its own pool. The schema change is trivial. The product implication is large.
2. **LLM-extracted rules from the negative pool.** The current "avoid" rules are partially heuristic. A dedicated step that compares the positive and negative pools and writes natural-language rules would generalize better than any hand-coded list.
3. **Cold-start UX.** When retrieval returns no relevant neighbors, the UI should prompt the user to write the first reference campaign, rather than silently generating a weak output. Active learning beats guessing.
4. **Real A/B integration.** Pipe generated subject lines into an actual A/B test and feed open and click rates back alongside the ratings. Ratings are a proxy. Open rates are the truth.
5. **Pairwise-comparison judge.** The current rubric judge scores outputs in isolation. A judge that selects between "A or B" removes absolute-scale drift and produces a more defensible evaluation metric.

## On the build itself

Two days. Approximately 600 lines. Built mock-LLM-first so the full pipeline could be verified without spending on tokens, while preserving identical code paths, prompts, and JSON parsing between the mock and the real call. Swapping to live Claude is a single environment variable.

## Why Klaviyo

The interesting problem in this category is not the model. It is everything around the model. It is the feedback plumbing that decides whether a rating changes behavior or disappears into a log. It is the retrieval strategy that determines whether the system remembers the right things. It is the evaluation design that tells the team whether yesterday's change was real improvement or a vibes-based win. It is the product architecture that decides whether a marketer feels like the system is actually listening.

Klaviyo occupies a rare position in this space. The customer data is structured, the outputs are measurable in production through open and click rates, and the user base is deep enough to expose the exact drift and personalization problems that make this category hard. That combination, structured signals, measurable outcomes, and real scale, is where retrieval-backed feedback systems stop being a clever demo and become a product.

That is the work I want to do. That is the team I want to do it with. If you are reading this as part of the AI Builder Resident process, Signal Loop is the shortest possible argument for why I would be useful in the room.

Heer
