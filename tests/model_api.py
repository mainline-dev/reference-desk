"""Stand-ins for the packages scripts/llm.py talks to a model through, so the tests need
neither of them, no key and no network."""
import types


class APIStatusError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code, self.message, self.body = status_code, message, {"error": {"message": message}}


class APIConnectionError(Exception):
    """The API could not be reached."""


class ModelAPI:
    """Records every request, with the address it went to. Replies with the text given, or what a
    function of the request gives, or refuses with an error."""

    def __init__(self, reply="", provider=None, refuses=None, cuts_off=lambda request: False):
        self.reply, self.provider, self.refuses, self.requests = reply, provider, refuses, []
        self.cuts_off = cuts_off  # whether a request's reply reaches the length limit

    def modules(self):
        """The modules llm.py imports, to put in sys.modules while it loads."""
        dotenv, openai = types.ModuleType("dotenv"), types.ModuleType("openai")
        dotenv.load_dotenv = lambda: None  # the tests' settings never come from a real .env
        openai.APIStatusError, openai.APIConnectionError = APIStatusError, APIConnectionError
        openai.OpenAI = self.client
        return {"dotenv": dotenv, "openai": openai}

    def client(self, base_url, api_key):
        def create(**request):
            self.requests.append({"base_url": base_url, **request})
            if self.refuses:
                raise self.refuses
            reply = self.reply(request) if callable(self.reply) else self.reply
            message = types.SimpleNamespace(content=reply)
            finish = "length" if self.cuts_off(request) else "stop"
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason=finish)], usage=None,
                                         model_extra={"provider": self.provider})
        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
