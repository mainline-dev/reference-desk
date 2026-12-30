"""Questions only go to model providers that keep no data (Mainline story E2271AFD):
the rules in scripts/llm.py, with a stand-in for the model's API.
Run from the repo root: uv run python -m unittest discover -s tests"""
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from model_api import APIStatusError, ModelAPI

LLM = Path(__file__).parent.parent / "scripts" / "llm.py"


def ask(api, **env):
    """Asks a question with these settings and no others, as answer.py does."""
    spec = importlib.util.spec_from_file_location("llm_under_test", LLM)
    llm = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, api.modules()), \
            mock.patch.dict(os.environ, {"REFDESK_API_KEY": "key", **env}, clear=True):
        spec.loader.exec_module(llm)
        return llm.chat(llm.settings(), "rules", "question")


class ReplyLength(unittest.TestCase):
    def test_a_reply_that_reaches_the_limit_is_not_used(self):
        """A reasoning model can spend the whole limit before it starts to answer."""
        api = ModelAPI(reply="Half an ans", cuts_off=lambda request: True)
        with self.assertRaises(SystemExit) as stopped:
            ask(api)
        self.assertIn("cut off at 10,000 tokens", str(stopped.exception))
        self.assertEqual([r["max_tokens"] for r in api.requests], [10_000])


class ZeroDataRetention(unittest.TestCase):
    def test_no_zero_retention_provider(self):
        api = ModelAPI(refuses=APIStatusError(404, "No endpoints found matching your data policy"))
        with self.assertRaises(SystemExit) as stopped:
            ask(api)
        self.assertIn("No zero data retention provider", str(stopped.exception))
        self.assertEqual([r["extra_body"] for r in api.requests], [{"provider": {"zdr": True}}])  # asked once, with it

    def test_a_hosted_provider_cannot_be_used_with_zero_retention_off(self):
        for url in ["", "https://openrouter.ai/api/v1", "https://8.8.8.8/v1", "https://localhost.example.com/v1",
                    "https://localhost@example.com/v1", "http://100.64.0.1/v1", "http://[2606:4700::1111]/v1",
                    "http://[::ffff:8.8.8.8]/v1", "not a url", "http://[broken"]:
            with self.subTest(url=url):
                api = ModelAPI(reply="an answer")
                with self.assertRaises(SystemExit) as stopped:
                    ask(api, REFDESK_ZDR="false", REFDESK_BASE_URL=url)
                self.assertIn("zero data retention can be off only for a model on your own network",
                              str(stopped.exception))
                self.assertEqual(api.requests, [])

    def assert_reached(self, urls):
        for url in urls:
            with self.subTest(url=url):
                api = ModelAPI(reply="an answer")
                self.assertEqual(ask(api, REFDESK_ZDR="false", REFDESK_BASE_URL=url)[0], "an answer")
                self.assertEqual([r["base_url"] for r in api.requests], [url])

    def test_a_model_on_this_computer_can_be_used_with_zero_retention_off(self):
        self.assert_reached(["http://localhost:11434/v1", "http://127.0.0.1:5001/v1", "http://[::1]:11434/v1"])

    def test_a_model_on_another_of_my_computers_can_be_used_with_zero_retention_off(self):
        self.assert_reached(["http://192.168.1.20:11434/v1", "http://10.0.0.5:5001/v1", "http://172.16.4.2/v1",
                             "http://gpu-pc.local:11434/v1", "http://GPU-PC.local./v1", "http://[fd12:3456::1]/v1"])


if __name__ == "__main__":
    unittest.main()
