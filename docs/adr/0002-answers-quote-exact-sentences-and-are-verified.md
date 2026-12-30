# Answers quote exact sentences, and every quote is verified

Status: Accepted

## Context and Problem Statement

A model answering from retrieved passages can say things the passages
do not, and cite passages that do not support it. In generative search
engines "a mere 51.5% of generated sentences are fully supported by
citations and only 74.5% of citations support their associated
sentence" (Liu et al. 2023). On ELI5, "even the best models lack
complete citation support 50% of the time" (Gao et al. 2023). A reader
of the reference desk needs to know which words come from a source.

## Considered Options

- Free answers citing passages, unchecked
- Free answers citing passages, checked by a second model
- Answers built from exact quotes, each with its passage number,
  checked by a program against the passage text

## Decision Outcome

Exact quotes, checked by a program. The model sees the top 8 passages
as [c1] to [c8], with links reduced to their words, and must quote
exact sentences with their passage numbers. verify.py finds each quote
in its passage's text, ignoring white space, link markup, the case of
the quote's first letter, the style of quote marks, and bold, italic
and code marks. Every word and all other punctuation must match. It
records the exact slice of the chunk text each checked quote matched,
and shows the quote as the source has it.

Quote marks and bold, italic and code marks were added on 30 December
2026. In the first scoring run of 29 questions, 5 answers failed only
because the model wrote 'logfile' for "logfile" or left out bold marks.

Headings were added the same day. The model is shown the headings above
each passage, and Twelve-Factor writes its rules as headings, so real
quotes were flagged. A heading counts if it is above the cited passage,
is quoted whole and ends as a sentence does. Its number may be left out.
Labels, titles and questions do not count. The answer says that the
quote is a heading.

Every part of an answer is checked (an exact quote), unchecked (the
model's own words beside a checked quote, labelled as its wording) or
flagged (a sentence with no quote, or a quote not in its passage).
Quote coverage, the share of the answer's words inside checked quotes,
is saved with each answer, with the prompt version that produced it.
With the structured prompt (v3) the model returns JSON quotes, an
optional summary and an optional note of disagreement, and the answer
is rendered from what checked.

Prompt v4, added on 30 December 2026, asks for each side of a
disagreement on its own, with its quotes. The answer names each side's
source, or its page when one source holds both. The disagreement is
flagged unless there are two sides or more, each with a checked quote
from a page that no other side quotes. That the quotes really disagree
is still the model's judgement.

In a run of the dev questions, v4 reported a disagreement on 10 of 19
ordinary questions whose passages agree. Prompt v5 also asks what the
sides conflict on, and says that passages disagree only if a team could
not follow both. It did so on 2 of the 19, and 17 of 29 dev answers
passed with it, against 15 with v1.

Prompts v6 and v7 also ask for a correction when the question assumes
something the passages contradict. The correction comes first in the
answer, and is flagged unless one of its own quotes checks. v6 corrected
4 of the 19 ordinary questions. v7 corrects only a question that cannot
be answered as it is asked, and corrected 1 of them. v7 is the default,
as 18 of 29 dev answers passed with it. It has a cost: v6 and v7
reported no disagreement on any dev question, and missed the one that v4
and v5 found.

Five questions with real disagreements were then added to the dev set, and
v7 reported one of them. Two more prompts were tried on 30 December 2026,
and neither is the default. v8 is v7 with a second request that only looks
for disagreements. It found 4 of the real ones, and reported one on 8 of
the 19 ordinary questions. v9 also checks each disagreement found with a
third request, which asks whether one team could follow both sides. It
turned down all 13 it was shown, the real ones included. The model can find
a disagreement but cannot tell a real one from a false one. Both prompts
are kept, to try again with a stronger model.

This applies the AIS framework of Rashkin et al. (2023), under which
output about the world "is to be verified against an independent,
provided source", with a check a program can run.

When the passages do not answer the question, the reply is "Not in the
sources." (or, from v3 on, an empty list of quotes). As with unanswerable
questions in SQuAD, a system must "determine when no answer is
supported by the paragraph and abstain from answering" (Rajpurkar et
al. 2018).

### Consequences

A checked quote is in its source, word for word, and can be traced to
the exact characters it came from. A quote changed by one word is
flagged, so strictness costs some answers a reader would accept. The
check shows that a quote is in a passage, not that it answers the
question; the model's own words around it stay unchecked and are shown
as such.

## References

Gao, T., Yen, H., Yu, J. and Chen, D. (2023). Enabling Large Language
Models to Generate Text with Citations. In Proceedings of the 2023
Conference on Empirical Methods in Natural Language Processing, pp.
6465-6488. Association for Computational Linguistics.
https://doi.org/10.18653/v1/2023.emnlp-main.398

Liu, N., Zhang, T. and Liang, P. (2023). Evaluating Verifiability in
Generative Search Engines. In Findings of the Association for
Computational Linguistics: EMNLP 2023, pp. 7001-7025. Association for
Computational Linguistics.
https://doi.org/10.18653/v1/2023.findings-emnlp.467

Rajpurkar, P., Jia, R. and Liang, P. (2018). Know What You Don't Know:
Unanswerable Questions for SQuAD. In Proceedings of the 56th Annual
Meeting of the Association for Computational Linguistics (Volume 2:
Short Papers), pp. 784-789. Association for Computational Linguistics.
https://doi.org/10.18653/v1/P18-2124

Rashkin, H., Nikolaev, V., Lamm, M., Aroyo, L., Collins, M., Das, D.,
Petrov, S., Tomar, G. S., Turc, I. and Reitter, D. (2023). Measuring
Attribution in Natural Language Generation Models. Computational
Linguistics, 49(4), 777-840. https://doi.org/10.1162/coli_a_00486
