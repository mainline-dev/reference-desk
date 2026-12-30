#!/usr/bin/env -S uv run --quiet python
"""Check a saved answer's quotes against the passages they cite.

Each claim should quote one exact sentence in double quotes followed by its
passage number, like "Work integrates to trunk at least daily." [c2]. Every
part of the answer gets one of three outcomes:

  checked    a quote found in its passage's text (not embed_text), ignoring
             white space, link markup, the case of its first letter, the
             style of quote marks, and bold, italic and code marks. Every word
             and all other punctuation must match. The model sees each
             [words](url) as its words, so that is what a quote is matched to.
             A quote is shown as its source has it. A heading above the passage
             can be quoted too, if it is a whole sentence and quoted whole
  unchecked  the model's own words in a sentence that also has a checked quote:
             shown dimmed, as the model's wording, not from a source
  flagged    a quote not in its passage or without a passage number, and the
             model's words in a sentence with no checked quote

With prompt v3 the reply is JSON: quotes, each with its passage, and an
optional summary and disagreement in the model's own words. Each quote is
checked the same way, and the answer is rendered from the result: checked
quotes with their source's title, URL, licence and attribution, failed quotes
marked flagged, and the summary and disagreement labelled as the model's
wording. An empty quotes list means "Not in the sources.".

Prompt v4 asks for each side of a disagreement on its own: a position in the
model's words, with its quotes. The answer names the source of each side, or
its page when the sides are from one source. The disagreement is flagged unless
there are two sides or more, each with a checked quote from a page that no
other side quotes. Prompt v5 also asks what the sides conflict on, and is
flagged without it. That the quotes really disagree is the model's judgement.

Prompts v6 and v7 also ask for a correction when the question assumes something the
passages contradict: the model's words, with their own quotes. It comes first
in the answer, and is flagged unless one of those quotes checks.

Prompt v8 is v7 with a second request, which only looks for disagreements. Its
reply is saved beside the answer, and its sides are checked in the same way. If
it failed, the answer says that disagreements were not checked. Prompt v9 also
checks a disagreement it finds with a third request, and leaves it out unless
every side is recommended by its quotes and a team could not follow them all.

An answer with a checked quote also says that its text was adapted for search.

Quote coverage is the share of the answer's words that are inside checked
quotes (for v3, of the rendered answer's quotes, summary and disagreement). The outcome counts, the coverage and every quote (with, when checked,
its chunk and the exact slice of the chunk's text it matched, or the heading) are
saved in the answer file.

Usage (from the repo root): ./scripts/verify.py [corpus/answers/<file>.json]
With no file, checks the latest answer. Exits 1 if anything is flagged.
"""
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple

CHUNKS = Path("corpus/chunks.jsonl")
UNITS = Path("corpus/units.jsonl")
SOURCES = Path(__file__).resolve().parents[1] / "sources.toml"
ANSWERS = Path("corpus/answers")
NOT_IN_SOURCES = "Not in the sources."
NOT_LOOKED = "Disagreements between the sources were not checked."
ADAPTED = "The quotes are from text that was adapted for search: see SOURCES.md."

# A quote in straight or curly double quotes, and the [cN] straight after it, if any.
QUOTE = re.compile(r'["“](?P<quote>[^"“”]+)["”](?:\s*\[c(?P<n>\d+)\])?')
CITATION = re.compile(r"\[c\d+\]")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")  # a Markdown link or image: its words, then (url)
# Bold, italic or code: the same mark on both sides of some words in one paragraph.
SPAN = r"(?:(?!\n\s*\n).)+?"
MARKED = re.compile(
    rf"(?<!`)(?P<tick>`{{1,2}})(?!`)(?P<code>{SPAN})(?<!`)(?P=tick)(?!`)"
    rf"|(?<![\w*])(?P<star>\*{{1,3}})(?![\s*])(?P<starred>{SPAN})(?<![\s*])(?P=star)(?![\w*])"
    rf"|(?<!\w)(?P<line>_{{1,3}})(?![\s_])(?P<lined>{SPAN})(?<![\s_])(?P=line)(?!\w)", re.S)
ONE_QUOTE_MARK = str.maketrans(dict.fromkeys('"“”‘’', "'"))
LIST_MARKER = re.compile(r"(?m)^[ \t]*(?:\d+[.)]|[-*+•])[ \t]+")  # "1. ", "- ": layout, not words
HEADING_NUMBER = re.compile(r"^\s*\d+\\?[.)]\s+")  # "2. " or "2\. " before a heading's words
HELD = re.compile(r"\x00(\d+)\x00")
# Sentence breaks outside quotes: after . ! or ?, after a quote or citation when a
# new sentence starts, and at line breaks.
BREAK = re.compile(r"(?<=[.!?])\s+|(?<=[\]\x00])\s+(?=[A-Z\x00])|\n+")
WORD = re.compile(r"\w+(?:['’-]\w+)*")
DIM, PLAIN = ("\x1b[2m", "\x1b[0m") if sys.stdout.isatty() else ("", "")


def flat(text):
    return " ".join(text.split())


def reduce_links(text):
    """(text with each Markdown link or image reduced to its words, the index in
    text of each character of that, and the (start, end) of each link in text).

    The model is shown the reduced text, and quotes are found in it, so a quote
    can always be traced back to its exact slice of the original."""
    parts, where, links, last = [], [], [], 0
    for match in LINK.finditer(text):
        parts += [text[last:match.start()], match.group(1)]
        where += [*range(last, match.start()), *range(match.start(1), match.end(1))]
        links.append((match.start(), match.end()))
        last = match.end()
    parts.append(text[last:])
    where += range(last, len(text))
    return "".join(parts), where, links


def drop_marks(text):
    """(text without its bold, italic and code marks and with every quote mark as ', the
    index in text of each character of that, and each pair of marks as (start of the opening
    one, its end, start of the closing one, its end)).

    Only a pair around some words is a mark: the stars in "*.md and *.txt" and the
    underscore in MAX_SIZE stay, as does everything inside code."""
    marks = []

    def look(start, end):
        for match in MARKED.finditer(text[start:end]):
            kind = match.lastgroup
            inside = start + match.start(kind), start + match.end(kind)
            marks.append((start + match.start(), *inside, start + match.end()))
            if kind != "code":
                look(*inside)

    look(0, len(text))
    dropped = {i for a, b, c, d in marks for i in (*range(a, b), *range(c, d))}
    kept = [i for i in range(len(text)) if i not in dropped]
    return "".join(text[i] for i in kept).translate(ONE_QUOTE_MARK), kept, marks


def match_at(quote, text):
    """The (start, end) slice of text that a quote matches, ignoring white space and the case
    of the quote's first letter, or None."""
    target = flat(quote)
    if not target:
        return None
    squeezed, at = [], []  # text with each run of white space as one space
    for match in re.finditer(r"\s+|\S+", text):
        if match.group().isspace():
            squeezed.append(" ")
            at.append(match.start())
        else:
            squeezed.append(match.group())
            at += range(match.start(), match.end())
    squeezed = "".join(squeezed)
    k = squeezed.find(target)
    if k < 0 and target[0].isalpha():
        k = squeezed.find(target[0].swapcase() + target[1:])
    return None if k < 0 else (at[k], at[k + len(target) - 1] + 1)


def match_ignoring_marks(quote, text):
    """The (start, end) slice of text that a quote matches when the style of quote marks and
    bold, italic and code marks are ignored too, or None. A slice that starts or ends at a
    mark takes the mark."""
    plain, kept, marks = drop_marks(text)
    span = match_at(drop_marks(quote)[0], plain)
    if span is None:
        return None
    start, end = kept[span[0]], kept[span[1] - 1] + 1
    for opening, inside, closing, after in reversed(marks):  # inner marks first
        start = opening if start == inside else start
        end = after if end == closing else end
    return start, end


def locate(quote, text):
    """The (start, end) slice of text that a quote matches, or None.

    Ignores white space, link markup and the case of the quote's first letter
    (a sentence quoted from mid-sentence starts with a capital). Failing that, also
    ignores the style of quote marks and bold, italic and code marks. Every word and
    all other punctuation must match. A quote that starts or ends inside a link takes
    the whole link, so the slice never cuts through its markup."""
    reduced, where, links = reduce_links(text)
    span = match_at(quote, reduced) or match_ignoring_marks(quote, reduced)
    if span is None:
        return None
    start, end = where[span[0]], where[span[1] - 1] + 1
    for link_start, link_end in links:
        if link_start <= start < link_end:
            start = link_start
        if link_start < end <= link_end:
            end = link_end
    return start, end


def as_in_source(quote, source):
    """A checked quote as its source has it: the quote itself, unless it only matched the
    source's slice by ignoring quote marks or bold marks."""
    written = reduce_links(source)[0]
    return quote if match_at(quote, written) else flat(written)


def heading_quoted(quote, headings):
    """The one of these headings that a quote is of, without its number, or None. Only a heading
    that ends as a sentence does can be quoted, and only whole: the rest are labels, or
    questions. The quote may leave out the number and the full stop."""
    for heading in headings:
        sentence = HEADING_NUMBER.sub("", heading).strip()
        if sentence.endswith((".", "!")):
            span = locate(HEADING_NUMBER.sub("", quote), sentence)
            if span and span[0] == 0 and span[1] >= len(sentence) - 1:
                return sentence
    return None


def words(text):
    """The words in some answer text, leaving out [cN] citations and list markers."""
    return WORD.findall(CITATION.sub(" ", LIST_MARKER.sub("", text)))


def sentences(answer):
    """(quotes, wording) for each sentence of the answer.

    quotes is [(quote, passage number or None)]. wording is the model's own
    words in the sentence, with its quotes and citations taken out, or "".
    Quotes are held aside first, so the full stops inside them do not split
    sentences.
    """
    quotes = []

    def hold(match):
        quotes.append((match.group("quote"), int(match.group("n")) if match.group("n") else None))
        return f"\x00{len(quotes) - 1}\x00"

    found = []
    for sentence in BREAK.split(QUOTE.sub(hold, LIST_MARKER.sub("", answer))):
        held = [quotes[int(i)] for i in HELD.findall(sentence)]
        wording = flat(CITATION.sub(" ", HELD.sub(" ", sentence)))
        wording = wording if re.search(r"\w", wording) else ""
        if held or wording:
            found.append((held, wording))
    return found


STRUCTURED = {"v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10"}  # prompt versions whose reply is JSON: quotes, a summary and any disagreement
SIDED = {"v4", "v5", "v6", "v7", "v8", "v9", "v10"}  # those of them that give each side of a disagreement on its own
CONFLICT = {"v5", "v6", "v7", "v8", "v9", "v10"}  # those of them that also say what the sides conflict on
CORRECTS = {"v6", "v7", "v8", "v9", "v10"}  # those of them that correct what a question assumes
LOOKS = {"v8", "v9"}  # those of them that look for disagreements in a second request
CHECKS = {"v9"}  # those of them that check a disagreement found, in a third


def parse_quotes(items):
    """[(quote, passage number or None)] from a reply's list of quotes, or None if it is not one."""
    if not isinstance(items or [], list):
        return None
    quotes = []
    for item in items or []:
        if not isinstance(item, dict) or not isinstance(item.get("quote"), str):
            return None
        number = re.fullmatch(r"\[?c?(\d+)\]?", str(item.get("passage", "")).strip())
        quotes.append((item["quote"], int(number.group(1)) if number else None))
    return quotes


def parse_quoted(item, key):
    """(the item's text under this key, its quotes) from an item of a reply that has both, or
    None if it is not one."""
    quotes = parse_quotes(item.get("quotes")) if isinstance(item, dict) else None
    return None if quotes is None else (text_of(item, key), quotes)


def parse_sides(items):
    """[(position, quotes)] from a reply's list of sides, or None if it is not one. A side
    with neither is left out."""
    if not isinstance(items or [], list):
        return None
    sides = [parse_quoted(item, "position") for item in items or []]
    return None if None in sides else [side for side in sides if any(side)]


def parse_correction(item):
    """(wording, quotes) from a reply's correction of the question, () if there is none, or None
    if it is not one."""
    if isinstance(item or "", str):
        item = {"wording": item}
    correction = parse_quoted(item, "wording")
    return correction if correction is None or any(correction) else ()


def text_of(data, key):
    return data[key].strip() if isinstance(data.get(key), str) else ""


def parse_json(answer):
    """The JSON object in a structured reply, or None if it is not one."""
    text = answer.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)  # a model may fence its JSON
    try:
        data = json.loads(fenced.group(1) if fenced else text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def parse_structured(answer):
    """(quotes, summary, disagreement) from a structured reply, or None if it is not
    that JSON. quotes is [(quote, passage number or None)]; the others are "" if absent."""
    data = parse_json(answer)
    quotes = None if data is None else parse_quotes(data.get("quotes"))
    return None if quotes is None else (quotes, text_of(data, "summary"), text_of(data, "disagreement"))


class Reply(NamedTuple):
    """What a structured reply says. A part it leaves out, or that its prompt version does not
    ask for, is empty."""
    quotes: list  # [(quote, passage number or None)]
    summary: str
    disagreement: str
    sides: list  # [(position, quotes)]
    conflict: str  # what the sides conflict on: "" with no sides
    correction: tuple  # (wording, quotes)


def parse_reply(answer, version):
    """The Reply in an answer to this structured version, or None if it is not the JSON it asks for."""
    parsed, data = parse_structured(answer), parse_json(answer)
    sides = parse_sides(data.get("sides")) if parsed and version in SIDED else []
    correction = parse_correction(data.get("correction")) if parsed and version in CORRECTS else ()
    if parsed is None or sides is None or correction is None:
        return None
    conflict = text_of(data, "conflict") if sides and version in CONFLICT else ""
    return Reply(*parsed, sides=sides, conflict=conflict, correction=correction)


def parse_look(record):
    """(sides, conflict) from a record's second request, or None if it failed or its reply is not
    the JSON it asks for."""
    data = parse_json((record.get("look") or {}).get("answer") or "")
    sides = None if data is None else parse_sides(data.get("sides"))
    return None if sides is None else (sides, text_of(data, "conflict"))


def parse_check(record, sides):
    """Whether a record's third request says that this many sides really disagree, or None if it
    failed or its reply is not the JSON it asks for."""
    data = parse_json((record["look"].get("check") or {}).get("answer") or "") or {}
    recommends, could_follow_all = data.get("recommends"), data.get("could_follow_all")
    answers = [*recommends, could_follow_all] if isinstance(recommends, list) else []
    if len(answers) != sides + 1 or not all(isinstance(a, bool) for a in answers):
        return None
    return all(recommends) and not could_follow_all


def with_look(reply, look):
    """A Reply with the disagreement that the second request found, if it found one. A quote that
    is in one of its sides is not repeated before them."""
    if not look or not look[0]:
        return reply
    sides, conflict = look
    in_sides = [quote for _, quotes in sides for quote in quotes]
    return reply._replace(sides=sides, conflict=conflict, quotes=[q for q in reply.quotes if q not in in_sides])


def place(quote, chunk):
    """Where a quote is in a chunk: the start and end of its slice of the text, or else the
    heading above the text, or None."""
    span = locate(quote, chunk["text"])
    if span:
        return {"start": span[0], "end": span[1]}
    heading = heading_quoted(quote, chunk["heading_path"])
    return {"heading": heading} if heading else None


def checked_quote(quote, n, chunk, where):
    """What an answer's record keeps of a quote that checks, given where place() found it. A quote
    from the text also has its place in the page's text, and source_text is the quote as its
    source has it, if that differs."""
    outcome = {"quote": quote, "passage": n, "outcome": "checked", "chunk": chunk["id"], **where}
    if "heading" in where:
        source = where["heading"]
    else:
        source = chunk["text"][where["start"]:where["end"]]
        outcome["unit_start"] = chunk["start"] + where["start"]
        outcome["unit_end"] = chunk["start"] + where["end"]
    source_text = as_in_source(quote, source)
    if source_text != quote:
        outcome["source_text"] = source_text
    return outcome


def find(quote, n, ids, chunks):
    """(the quote's chunk or None, where in it the quote is, as place() gives it, or None,
    and why it does not check, or None if it does)."""
    if n is None:
        return None, None, "the quote has no passage number"
    if not 1 <= n <= len(ids):
        return None, None, f"[c{n}] is not one of the {len(ids)} passages"
    chunk = chunks.get(ids[n - 1])
    if chunk is None:
        return None, None, f"{ids[n - 1]} is no longer in {CHUNKS}"
    where = place(quote, chunk)
    return chunk, where, None if where else f"not in [c{n}] ({chunk['id']})"


def credit(chunk, units):
    """The lines that credit the page a chunk is from: its title and a link to the original,
    then its licence and attribution."""
    unit = units.get(chunk["unit_id"], {})
    title, url = unit.get("title", chunk["heading_path"][0]), unit.get("url") or unit.get("path", chunk["unit_id"])
    return [f"{title}, {url}", f"{unit.get('licence', '?')}. {unit.get('attribution', '?')}"]


def on_other_sides(n, sides):
    """What the sides other than the one at n have between them. Each side is a set."""
    return set().union(*sides[:n], *sides[n + 1:])


def why_unbacked(positions, pages):
    """Why the sides of a disagreement do not hold up, or None if they do. pages is, for each
    side, the pages its checked quotes are from."""
    if len(positions) < 2:
        return "a disagreement needs two sides"
    if not all(positions):
        return "a side has no position"
    if not all(pages):
        return "a side has no checked quote"
    for n, side in enumerate(pages):
        if not side - on_other_sides(n, pages):
            return "a side has no page of its own"
    return None


def load_sources():
    """{source: its entry in sources.toml}, which has the name answers call it."""
    return tomllib.loads(SOURCES.read_text(encoding="utf-8"))


def name_sides(pages, units, config):
    """(the source all the sides are from, or None if there are more, and what to call each
    side). A side is called by its sources. Where another side has the same source, its pages
    are named too, or alone if there is only one source. config is what load_sources() returns."""

    def source(page):
        key = units.get(page, {}).get("source") or page.split("/")[0]
        return config.get(key, {}).get("name", key)

    sources = [{source(page) for page in side} for side in pages]
    every = set().union(*sources)
    only = every.pop() if len(every) == 1 else None
    names = []
    for n, side in enumerate(pages):
        others = on_other_sides(n, sources)
        called = set()
        for page in side:
            title = units.get(page, {}).get("title", page)
            shared = title if only else f"{source(page)} ({title})"
            called.add(shared if source(page) in others else source(page))
        names.append(" and ".join(sorted(called)))
    return only, names


def says_not_in_sources(answer, version):
    """Whether an answer says only that the sources do not answer the question."""
    parsed = parse_reply(answer, version) if version in STRUCTURED else None
    return flat(answer) == NOT_IN_SOURCES or bool(parsed and not any(parsed))


def worth_a_look(answer, version):
    """Whether to send the second request: the version has one, and there is an answer to add to."""
    return version in LOOKS and parse_reply(answer, version) is not None and not says_not_in_sources(answer, version)


def shown(part):
    """The text of one part of a checked answer: the model's words, or a quote as its source has it."""
    return part["wording"] if "wording" in part else part.get("source_text", part["quote"])


def cited(part):
    """A quote in quote marks, after "Heading:" if it is one, with its passage number if it has one."""
    label = "Heading: " if "heading" in part else ""
    return f'{label}"{shown(part)}"' + (f" [c{part['passage']}]" if part["passage"] else "")


def flagged(why):
    """What goes before a flagged part of a structured answer."""
    return f"Flagged ({why}): "


def render(parts):
    """A structured answer as readers see it, from its checked parts: each checked quote with
    its credit, each flagged one with why, and the model's words after what they are."""
    lines = []
    for part in parts:
        if "wording" in part:
            lines.append(part["lead"] + shown(part))
        elif part["outcome"] == "flagged":
            lines.append(flagged(part["why"]) + cited(part))
        else:
            lines.append("\n  ".join([cited(part), *part["credit"]]))
    if any(part["outcome"] == "checked" for part in parts):
        lines.append(ADAPTED)
    return "\n\n".join(lines)


class Outcomes:
    """Collects the outcome of each part of an answer: the parts in order, every quote, how
    many parts have each outcome, and how many words are in checked quotes."""

    def __init__(self, ids, chunks, units):
        self.ids, self.chunks, self.units = ids, chunks, units
        self.counts = {"checked": 0, "unchecked": 0, "flagged": 0}
        self.quotes, self.parts, self.covered = [], [], 0

    def find(self, quote, n):
        return find(quote, n, self.ids, self.chunks)

    def add_quote(self, quote, n, result):
        """Record one quote's outcome, given find()'s result."""
        chunk, where, problem = result
        if problem:
            outcome = {"quote": quote, "passage": n, "outcome": "flagged", "why": problem}
        else:
            self.covered += len(words(quote))
            outcome = checked_quote(quote, n, chunk, where)
        self.counts[outcome["outcome"]] += 1
        self.quotes.append(outcome)
        self.parts.append({**outcome, "credit": None if problem else credit(chunk, self.units)})

    def add_wording(self, text, supported, why, label="model's wording, not from a source", lead=""):
        """The model's own words: unchecked beside a checked quote, flagged without one. lead
        goes before them in a structured answer, to say what they are."""
        outcome = "unchecked" if supported else "flagged"
        self.counts[outcome] += 1
        self.parts.append({"wording": text, "outcome": outcome, "why": label if supported else why, "lead": lead})

    def add_correction(self, wording, quotes):
        """A correction of what the question assumes, then its quotes. No other quote supports it."""
        found = [(quote, n, self.find(quote, n)) for quote, n in quotes]
        if wording:
            supported, why = any(problem is None for *_, (_, _, problem) in found), "a correction with no checked quote"
            self.add_wording(wording, supported, why, "correction of the question, model's wording",
                             ("" if supported else flagged(why))
                             + "The question assumes something the sources contradict, model's wording: ")
        for quote, n, result in found:
            self.add_quote(quote, n, result)

    def weigh(self, sides, conflict, version):
        """(each side's quotes with what find() says of them, the pages its checked quotes are from,
        why the disagreement does not hold up or None if it does)."""
        found = [[(quote, n, self.find(quote, n)) for quote, n in quotes] for _, quotes in sides]
        pages = [{chunk["unit_id"] for *_, (chunk, _, problem) in side if problem is None} for side in found]
        why = why_unbacked([position for position, _ in sides], pages)
        if not why and version in CONFLICT and not conflict:
            why = "it does not say what the sides conflict on"
        return found, pages, why

    def add_sides(self, sides, conflict, version):
        """A disagreement: that there is one, then each side's position and its quotes."""
        found, pages, why = self.weigh(sides, conflict, version)
        only, names = name_sides(pages, self.units, load_sources())
        who, lead = f"Pages of {only}" if only and not why else "The sources", flagged(why) if why else ""
        if conflict:
            self.add_wording(conflict, not why, why, "what the sides conflict on, model's wording",
                             f"{lead}{who} disagree, model's wording: ")
        else:
            self.add_wording(f"{who} disagree.", not why, why, "the model's judgement, not from a source", lead)
        for (position, _), side, name in zip(sides, found, names):
            if position:
                unquoted = "a position with no checked quote"
                self.add_wording(position, bool(name), unquoted, f"position of {name}, model's wording",
                                 f"{name}, model's wording: " if name else flagged(unquoted))
            for quote, n, result in side:
                self.add_quote(quote, n, result)

    def add_reply(self, reply, version):
        """Every part of a structured reply, in the order readers see them."""
        if reply.correction:
            self.add_correction(*reply.correction)
        for quote, n in reply.quotes:
            self.add_quote(quote, n, self.find(quote, n))
        if reply.sides:
            self.add_sides(reply.sides, reply.conflict, version)
        supported = self.counts["checked"] > 0
        if reply.summary:
            self.add_wording(reply.summary, supported, "a summary with no checked quote",
                             "summary, model's wording", "Summary, model's wording: ")
        if reply.disagreement and version in SIDED:
            why = "a disagreement without its sides"
            self.add_wording(reply.disagreement, False, why, lead=flagged(why))
        elif reply.disagreement:
            self.add_wording(reply.disagreement, supported, "a disagreement with no checked quote",
                             "disagreement, model's wording", "Disagreement, model's wording: ")


def sides_to_check(record, chunks, units):
    """The sides of the disagreement that a record's second request found, if its version checks
    them and their quotes hold up, or None: [(position, [(quote, page title, headings)])]."""
    version, look = record["prompt_version"], parse_look(record)
    if version not in CHECKS or not look or not look[0]:
        return None
    found, _, why = Outcomes(record["chunks"], chunks, units).weigh(*look, version)
    if why:
        return None
    return [(position, [(quote, units.get(chunk["unit_id"], {}).get("title", chunk["heading_path"][0]),
                         chunk["heading_path"])
                        for quote, _, (chunk, _, problem) in side if problem is None])
            for (position, _), side in zip(look[0], found)]


def settled_look(record, outcomes):
    """(sides, conflict) to show from a record's second request, with no sides if there is no
    disagreement, or None if disagreements were not checked."""
    version, look = record["prompt_version"], parse_look(record)
    if version not in CHECKS or not look or not look[0]:
        return look
    if outcomes.weigh(*look, version)[2]:
        return [], ""  # its quotes do not hold it up, so there was nothing to check
    real = parse_check(record, len(look[0]))
    return None if real is None else look if real else ([], "")


def check(record, more_chunks=(), more_units=()):
    """Work out whether every part of an answer is checked, unchecked or flagged, and add the
    counts, the quotes and quote coverage to its record. Prints nothing: returns what report()
    needs to show it. The answer may also quote more_chunks, from more_units, which are not in
    the corpus."""
    raw = CHUNKS.read_bytes()
    chunks = {c["id"]: c for c in [*map(json.loads, raw.decode("utf-8").splitlines()), *more_chunks]}
    units = {u["id"]: u for u in [*map(json.loads, UNITS.read_text(encoding="utf-8").splitlines()), *more_units]}
    answer, version = record["answer"], record.get("prompt_version")
    outcomes = Outcomes(record["chunks"], chunks, units)
    structured = version in STRUCTURED
    parsed = parse_reply(answer, version) if structured else None
    no_claims = says_not_in_sources(answer, version)
    rendered, coverage, total = None, None, 0
    if no_claims:
        rendered = NOT_IN_SOURCES if structured else None
    elif structured and parsed is None:
        outcomes.add_wording(f"the reply is not the JSON prompt {version} asks for", False, "")
        coverage, rendered = 0.0, answer
    elif structured:
        # Verify each quote, then render the answer from what checked.
        look = settled_look(record, outcomes) if version in LOOKS else None
        outcomes.add_reply(with_look(parsed, look), version)
        rendered = render(outcomes.parts)
        if version in LOOKS and look is None:
            rendered += f"\n\n{NOT_LOOKED}"
        # Coverage of the rendered answer's content: its quotes and the model's lines,
        # not the credits and the note on adapted text the renderer adds.
        total = len(words(" ".join(map(shown, outcomes.parts))))
        coverage = round(outcomes.covered / total, 3) if total else None
    else:
        for quotes, wording in sentences(answer):
            found = [outcomes.find(quote, n) for quote, n in quotes]
            if wording:
                why = "the sentence quotes nothing" if not quotes else "its quote does not check"
                outcomes.add_wording(wording, any(problem is None for *_, problem in found), why)
            for (quote, n), result in zip(quotes, found):
                outcomes.add_quote(quote, n, result)
        total = len(words(answer))
        coverage = round(outcomes.covered / total, 3) if total else None

    record["claims"], record["quote_coverage"], record["quotes"] = outcomes.counts, coverage, outcomes.quotes
    if rendered is not None:
        record["rendered"] = rendered
    stale = record.get("chunks_sha256") and record["chunks_sha256"] != hashlib.sha256(raw).hexdigest()
    return {"parts": outcomes.parts, "no_claims": no_claims, "stale": bool(stale),
            "covered": outcomes.covered, "total": total, "from_json": parsed is not None and not no_claims}


def report(record, found):
    """Print a checked answer part by part, given its record and what check() returned."""
    if found["stale"]:
        print(f"warning: {CHUNKS} has changed since this answer; checking against the current text\n")
    if found["no_claims"]:
        print(f'No claims: the answer is "{NOT_IN_SOURCES}"')
    for part in found["parts"]:
        outcome = f"{part['outcome']:<11}"
        if "wording" in part:
            dim, plain = (DIM, PLAIN) if part["outcome"] == "unchecked" else ("", "")
            why = f"\n           {part['why']}" if part["why"] else ""
            print(f"{dim}{outcome}{part['wording']}{why}{plain}")
            continue
        print(f"{outcome}{cited(part)}")
        if part["outcome"] == "flagged":
            print(f"           {part['why']}")
        else:
            where = "heading" if "heading" in part else f"text[{part['start']}:{part['end']}]"
            for line in [*part["credit"], f"{part['chunk']} {where}"]:
                print(f"           {line}")
    counts, coverage = record["claims"], record["quote_coverage"]
    if found["from_json"]:
        print(f"\nRendered answer:\n\n{record['rendered']}")  # says itself that the text was adapted
    elif counts["checked"]:
        print(f"\n{ADAPTED}")
    if coverage is not None:
        print(f"\n{counts['checked']} checked, {counts['unchecked']} unchecked, {counts['flagged']} flagged. "
              f"Quote coverage {coverage:.0%} ({found['covered']} of {found['total']} words in checked quotes)")


def verify(path):
    """Check a saved answer, save what was found in its file, and return 1 if anything is flagged."""
    path = Path(path)
    record = json.loads(path.read_text(encoding="utf-8"))
    print(f"Verifying {path}")
    report(record, check(record))
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if record["claims"]["flagged"] else 0


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        saved = sorted(ANSWERS.glob("*.json"))
        if not saved:
            sys.exit(f"No answers in {ANSWERS}")
        path = saved[-1]
    sys.exit(verify(path))


if __name__ == "__main__":
    main()
