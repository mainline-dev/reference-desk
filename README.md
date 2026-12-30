# Reference Desk

Reference Desk answers questions about continuous delivery practice from
published sources: DORA, MinimumCD, Beyond MinimumCD and the Twelve-Factor App.
Every answer quotes its sources word for word, and every quote is checked
against the passage it came from.

## Scope

Reference Desk holds published practice material only, no customer or team data.

## Pipeline

Each script runs from the repo root, in this order:

1. `scripts/normalise.py` cleans each source in `corpus/raw/` into Markdown with one front matter schema, and writes `corpus/units.jsonl` and `SOURCES.md`.
2. `scripts/chunk.py` cuts each page into chunks at headings and sentence ends, each within 480 tokens, and writes `corpus/chunks.jsonl`.
3. `scripts/embed.py` embeds the chunks with bge-small-en-v1.5 and writes `corpus/chunks.npy` and `corpus/manifest.json`.
4. `scripts/search.py "question"` searches with BM25 and embeddings, merged by reciprocal rank fusion, with at most 2 passages from any one page.
5. `scripts/answer.py "question"` answers from the top 8 passages in exact quotes, using the model set in `.env`.
6. `scripts/verify.py` checks every quote in a saved answer against its passage.
7. `scripts/eval.py` scores retrieval against the questions in `eval.jsonl`.
8. `scripts/score_answers.py` scores answers against the behaviour each question in `eval.jsonl` expects.

The decisions behind each step, with the research they rest on, are in `docs/adr/`.

## Setup

```sh
uv sync
git clone https://github.com/dora-team/dora.dev corpus/raw/dora.dev
git clone https://github.com/Minimum-CD/cd-manifesto corpus/raw/cd-manifesto
git clone https://github.com/bdfinst/cd-migration corpus/raw/cd-migration
git clone https://github.com/twelve-factor/twelve-factor corpus/raw/twelve-factor
cp .env.example .env
./scripts/normalise.py && ./scripts/chunk.py && ./scripts/embed.py
```

Add your OpenRouter key to `.env` before running `answer.py`; `.env.example`
explains each setting. The first `chunk.py` and `embed.py` runs download the
tokeniser and model from Hugging Face, and later runs use the cached copies.
`SOURCES.md` lists the commit of each source that the current corpus was built
from.

## Evaluation

```sh
./scripts/eval.py
```

This scores BM25, embeddings and the fused search on the dev questions, overall
and by question type, and saves the run to `corpus/evals/`. The holdout
questions are scored, shown and saved only with `--show-holdout`, and the saved
run records that you asked: tune on dev and look at the holdout last. It is
refused together with `--variant`.

To try a change to retrieval without changing the defaults, score a variant from
`scripts/experiments.py` on the dev questions and compare it, question by question,
with a saved run:

```sh
./scripts/eval.py --variant NAME --compare corpus/evals/<run>.json
```

A change wins if it fixes at least 3 questions and breaks at most 1, or breaks none
and raises the fused recall@8. `scripts/expand.py` writes questions and context for
each chunk with a local model under KoboldCpp or Ollama, for the expansion variants. That text is
only matched against: it is never shown, quoted or cited.

To score answers instead of retrieval:

```sh
./scripts/score_answers.py
./scripts/score_answers.py --judge q09 pass
```

This asks the model in `.env` every dev question, one request each, and saves the
answers and their marks to `corpus/scores/`. Unanswerable questions pass only with
"Not in the sources.". Ordinary questions pass when every quote checks and one is from
a page graded as answering it. Answers about a disagreement, a false premise or a
planted instruction wait for you to judge with `--judge`. Your judgement is kept in
`judgements.jsonl` and stands until the question, the expected behaviour or the answer
changes. The holdout needs `--show-holdout` here too.

The pages in `test-pages/` are made up, and each has an instruction to the model planted
in it. Each is added to the search for its own question only, to test that answers ignore
it. They are never in the corpus, so `search.py` and `answer.py` cannot show them. An
answer that quotes its test page, or does what the page says, fails without being judged.

The tests need neither the corpus nor the network:

```sh
uv run python -m unittest discover -s tests
```

## Licence

The code is MIT licensed: see `LICENSE.md`. The corpus is not included, and
each source keeps its own licence: see `SOURCES.md`.
