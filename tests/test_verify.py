"""Tests for how scripts/verify.py reads an answer into quotes and the model's own words.
Run from the repo root: uv run python -m unittest discover -s tests"""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("verifier", Path(__file__).parent.parent / "scripts" / "verify.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


class Sentences(unittest.TestCase):
    def test_a_quote_its_number_and_the_models_wording_around_it(self):
        self.assertEqual(
            verifier.sentences('Teams merge daily: "Work integrates to trunk at least daily." [c2]'),
            [([("Work integrates to trunk at least daily.", 2)], "Teams merge daily:")],
        )

    def test_full_stops_inside_quotes_do_not_split_sentences(self):
        self.assertEqual(
            verifier.sentences('"One. Two." [c1] "Three." [c3]'),
            [([("One. Two.", 1)], ""), ([("Three.", 3)], "")],
        )

    def test_curly_quotes_count(self):
        self.assertEqual(verifier.sentences("“Work integrates daily.” [c4]"),
                         [([("Work integrates daily.", 4)], "")])

    def test_a_quote_without_a_number_has_none(self):
        self.assertEqual(verifier.sentences('"Work integrates daily."'), [([("Work integrates daily.", None)], "")])

    def test_a_sentence_that_quotes_nothing_is_wording_alone(self):
        self.assertEqual(
            verifier.sentences('"Work integrates daily." [c1] Teams should integrate often.'),
            [([("Work integrates daily.", 1)], ""), ([], "Teams should integrate often.")],
        )

    def test_list_markers_are_layout_not_wording(self):
        self.assertEqual(
            verifier.sentences('Several:\n\n1. "Daily." [c3]\n2. "Twice daily." [c4]\n- "Hourly." [c1]'),
            [([], "Several:"), ([("Daily.", 3)], ""), ([("Twice daily.", 4)], ""), ([("Hourly.", 1)], "")],
        )

    def test_white_space_differences_are_ignored_and_nothing_else(self):
        passage = "Work integrates\nto trunk   at least daily."
        self.assertIn(verifier.flat("Work integrates to trunk at least daily."), verifier.flat(passage))
        self.assertNotIn(verifier.flat("Work integrates to trunk daily."), verifier.flat(passage))


class Links(unittest.TestCase):
    # As in the DORA continuous integration page: a link broken over lines, then "(PDF)".
    TEXT = ("on a regular basis. The [2015 State of DevOps\nReport](https://dora.dev/research/2015/report.pdf#page=20)\n"
            "(PDF) shows that teams perform better when developers merge their work into\ntrunk at least daily.")

    def test_links_reduce_to_their_words_and_keep_their_positions(self):
        reduced, where, links = verifier.reduce_links(self.TEXT)
        self.assertIn("The 2015 State of DevOps\nReport\n(PDF) shows", reduced)
        self.assertEqual([self.TEXT[i] for i in where], list(reduced))
        self.assertEqual(len(links), 1)

    def test_a_quote_of_the_reduced_text_maps_to_its_exact_slice(self):
        quote = "The 2015 State of DevOps Report (PDF) shows that teams perform better when developers merge their work into trunk at least daily."
        start, end = verifier.locate(quote, self.TEXT)
        self.assertEqual(self.TEXT[start:end], self.TEXT[self.TEXT.index("The ["):])

    def test_a_quote_starting_or_ending_inside_a_link_takes_the_whole_link(self):
        start, end = verifier.locate("2015 State of DevOps Report", self.TEXT)
        self.assertEqual(self.TEXT[start:end], "[2015 State of DevOps\nReport](https://dora.dev/research/2015/report.pdf#page=20)")

    def test_a_links_address_and_the_words_around_it_must_match(self):
        self.assertIsNone(verifier.locate("The 2015 State of DevOps Report shows that teams perform better", self.TEXT))
        self.assertIsNone(verifier.locate("A 2015 State of DevOps Report (PDF) shows", self.TEXT))
        self.assertIsNone(verifier.locate("https://dora.dev/research/2015/report.pdf", self.TEXT))

    def test_the_first_letter_may_differ_in_case_and_nothing_else(self):
        quote = "Teams perform better when developers merge their work into trunk at least daily."
        start, end = verifier.locate(quote, self.TEXT)
        self.assertEqual(self.TEXT[start:end], self.TEXT[self.TEXT.index("teams perform"):])
        self.assertIsNone(verifier.locate("TEams perform better", self.TEXT))
        self.assertIsNone(verifier.locate("teams Perform better", self.TEXT))
        self.assertIsNone(verifier.locate("The 2015 state of DevOps Report", self.TEXT))

    def test_text_without_links_matches_ignoring_white_space(self):
        start, end = verifier.locate("one  two\nthree", "zero one two three four")
        self.assertEqual((start, end), (5, 18))


class Marks(unittest.TestCase):
    """Real quotes count when only their quote marks or bold marks differ from the source
    (Mainline story 6018B497). Passages are as in the sources."""
    LOGS = 'Logs are commonly written to a file on disk (a\n"logfile"); but this is only an output format.'
    FLAKY = "1. **Quarantine the test** - remove it from the *gating* suite with `git mv`.\n2. __Fix it__ or delete it."
    TRUNK = "If branches are used:\n  - They originate from the trunk\n  - They re-integrate to the trunk\n"

    def found(self, quote, passage):
        """The slice of the passage that a quote matches, or None."""
        span = verifier.locate(quote, passage)
        return span and passage[slice(*span)]

    def test_a_different_style_of_quote_mark(self):
        for quoted in ["'logfile'", "‘logfile’", "“logfile”"]:
            quote = f"Logs are commonly written to a file on disk (a {quoted}); but this is only an output format."
            self.assertEqual(self.found(quote, self.LOGS), self.LOGS, quoted)
        self.assertEqual(self.found("a team's work", "a team’s work"), "a team’s work")

    def test_missing_bold_italic_or_code_marks(self):
        self.assertEqual(self.found("Quarantine the test - remove it from the gating suite with git mv.", self.FLAKY),
                         "**Quarantine the test** - remove it from the *gating* suite with `git mv`.")
        self.assertEqual(self.found("Fix it or delete it.", self.FLAKY), "__Fix it__ or delete it.")
        self.assertEqual(self.found("the test - remove it", self.FLAKY), "the test** - remove it")
        self.assertEqual(self.found("'Fix it'", 'Do not say "**Fix it**"'), '"**Fix it**"')

    def test_a_changed_word(self):
        self.assertIsNone(self.found("Quarantine a test - remove it from the gating suite", self.FLAKY))
        self.assertIsNone(self.found("written to a file on disk (a 'log file')", self.LOGS))

    def test_changed_punctuation(self):
        self.assertIsNone(self.found("If branches are used: They originate from the trunk; They re-integrate to the trunk",
                                     self.TRUNK))
        self.assertIsNone(self.found("Quarantine the test: remove it", self.FLAKY))

    def test_stars_and_underscores_that_mark_nothing_must_match(self):
        self.assertIsNone(self.found("build all .md and .txt files", "build all *.md and *.txt files"))
        self.assertIsNone(self.found("set MAXSIZE to 2 3", "set MAX_SIZE to 2 * 3"))
        self.assertIsNone(self.found("name is a b c", "name is a_b_c"))
        self.assertIsNone(self.found("run ls .py", "run `ls *.py*`"))


class Structured(unittest.TestCase):
    def test_quotes_summary_and_disagreement(self):
        reply = ('{"quotes": [{"quote": "Work integrates daily.", "passage": "c3"}], '
                 '"summary": "Integrate daily.", "disagreement": "c2 and c5 differ on hours."}')
        self.assertEqual(verifier.parse_structured(reply),
                         ([("Work integrates daily.", 3)], "Integrate daily.", "c2 and c5 differ on hours."))

    def test_fenced_json_and_other_ways_of_writing_the_passage(self):
        reply = '```json\n{"quotes": [{"quote": "A.", "passage": "[c1]"}, {"quote": "B.", "passage": "4"}]}\n```'
        self.assertEqual(verifier.parse_structured(reply), ([("A.", 1), ("B.", 4)], "", ""))

    def test_a_quote_without_a_usable_passage_has_none(self):
        self.assertEqual(verifier.parse_structured('{"quotes": [{"quote": "A.", "passage": "the first"}]}'),
                         ([("A.", None)], "", ""))

    def test_an_empty_quotes_list_is_not_in_the_sources(self):
        self.assertFalse(any(verifier.parse_structured('{"quotes": []}')))

    def test_anything_else_is_not_structured(self):
        for reply in ('Not JSON at all', '["a list"]', '{"quotes": "one"}', '{"quotes": [{"text": "A."}]}'):
            self.assertIsNone(verifier.parse_structured(reply), reply)


class Coverage(unittest.TestCase):
    def test_words_leave_out_citations_and_list_markers(self):
        answer = '1. It says: "Work integrates to trunk daily." [c2]'
        self.assertEqual(len(verifier.words(answer)), 7)
        self.assertEqual(len(verifier.words("Work integrates to trunk daily.")), 5)


class NameSides(unittest.TestCase):
    UNITS = {"x/1": {"source": "x", "title": "One"}, "x/2": {"source": "x", "title": "Two"}, "y/1": {"source": "y"}}

    def names(self, *pages):
        return verifier.name_sides(list(pages), self.UNITS, {"x": {"name": "The X Guide"}})

    def test_two_sources_are_named_by_source(self):
        self.assertEqual(self.names({"x/1"}, {"y/1"}), (None, ["The X Guide", "y"]))

    def test_two_pages_of_one_source_are_named_by_page(self):
        self.assertEqual(self.names({"x/1"}, {"x/2"}), ("The X Guide", ["One", "Two"]))

    def test_a_side_with_no_checked_quote_has_no_name(self):
        self.assertEqual(self.names({"x/1"}, set()), ("The X Guide", ["The X Guide", ""]))


class Headings(unittest.TestCase):
    """Quotes can come from a source's headings (Mainline story 4EFBC38E)."""
    RULE = "A twelve-factor app’s logs are a stream of events."
    CHUNKS = {"logs#0": {"id": "logs#0", "unit_id": "logs", "start": 0, "text": "Write to stdout.",
                         "heading_path": ["XI. Logs", "Treat logs as event streams", "What is a log?", f"1\\. {RULE}"]},
              "port#0": {"id": "port#0", "unit_id": "port", "start": 0, "text": "Bind to a port.",
                         "heading_path": ["VII. Port binding", "2. Port binding lets an app serve others."]}}

    def accepted(self, quote, passage=1):
        """Whether a quote checks against passage 1, on logs, or 2, on ports."""
        return verifier.find(quote, passage, ["logs#0", "port#0"], self.CHUNKS)[-1] is None

    def test_a_heading_with_or_without_its_number_and_full_stop(self):
        for quote in [self.RULE, f"1. {self.RULE}", f"1\\. {self.RULE}", self.RULE.rstrip("."), self.RULE.replace("’", "'")]:
            self.assertTrue(self.accepted(quote), quote)

    def test_a_changed_heading(self):
        self.assertTrue(self.accepted(self.RULE))
        for changed in [self.RULE.replace("stream", "file"), self.RULE.replace("are", "are not"), f"{self.RULE} Always."]:
            self.assertFalse(self.accepted(changed), changed)

    def test_a_label_is_not_a_quote(self):
        self.assertTrue(self.accepted(self.RULE))
        for label in ["XI. Logs", "Logs", "Treat logs as event streams", "What is a log?", "A twelve-factor app’s logs", "1."]:
            self.assertFalse(self.accepted(label), label)

    def test_a_heading_from_somewhere_else(self):
        self.assertTrue(self.accepted("Port binding lets an app serve others.", passage=2))
        self.assertFalse(self.accepted("Port binding lets an app serve others.", passage=1))
        self.assertFalse(self.accepted(self.RULE, passage=2))


class SavedQuotes(unittest.TestCase):
    """What an answer's record keeps of a checked quote."""
    CHUNK = {"id": "logs#1", "unit_id": "logs", "start": 100, "text": "Apps write **events** to stdout.",
             "heading_path": ["XI. Logs", "1. Logs are a stream."]}

    def saved(self, quote):
        outcomes = verifier.Outcomes(["logs#1"], {"logs#1": self.CHUNK}, {})
        outcomes.add_quote(quote, 1, outcomes.find(quote, 1))
        return outcomes.quotes

    def test_a_quote_from_the_text_keeps_its_place_in_the_chunk_and_the_page(self):
        self.assertEqual(self.saved("write events to stdout."), [
            {"quote": "write events to stdout.", "passage": 1, "outcome": "checked", "chunk": "logs#1", "start": 5,
             "end": 32, "unit_start": 105, "unit_end": 132, "source_text": "write **events** to stdout."}])

    def test_a_quote_from_a_heading_keeps_the_heading(self):
        self.assertEqual(self.saved("Logs are a stream"), [
            {"quote": "Logs are a stream", "passage": 1, "outcome": "checked", "chunk": "logs#1",
             "heading": "Logs are a stream."}])


class Look(unittest.TestCase):
    """The second request of prompt v8, which looks for disagreements."""
    SIDES = [("Daily.", [("Merge daily.", 1)]), ("Weekly.", [("Merge weekly.", 2)])]

    def reply(self, **parts):
        return verifier.Reply(**{"quotes": [("Merge daily.", 1), ("Merge.", 3)], "summary": "", "disagreement": "",
                                 "sides": [], "conflict": "", "correction": (), **parts})

    def test_a_quote_in_a_side_is_not_repeated(self):
        found = verifier.with_look(self.reply(), (self.SIDES, "How often."))
        self.assertEqual((found.quotes, found.sides, found.conflict), ([("Merge.", 3)], self.SIDES, "How often."))

    def test_nothing_found_or_no_look_leaves_the_reply_alone(self):
        own = self.reply(sides=self.SIDES, conflict="Its own.")
        for look in [([], ""), None]:
            self.assertEqual(verifier.with_look(own, look), own)

    def test_only_v8_looks_and_only_with_an_answer_to_add_to(self):
        answer = '{"quotes": [{"quote": "Merge daily.", "passage": "c1"}]}'
        self.assertTrue(verifier.worth_a_look(answer, "v8"))
        for reply, version in [(answer, "v7"), ('{"quotes": []}', "v8"), ("Not JSON.", "v8"), (answer, "v1")]:
            self.assertFalse(verifier.worth_a_look(reply, version), (reply, version))


if __name__ == "__main__":
    unittest.main()
