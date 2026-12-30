"""The answering model: its settings, and one chat call through the OpenAI client.

Settings come from .env at the repo root (git ignores it; see .env.example) or
from the environment, which wins:

  REFDESK_API_KEY   required
  REFDESK_BASE_URL  default https://openrouter.ai/api/v1
  REFDESK_MODEL     default z-ai/glm-5.4: GLM 5.4, which reasons before it answers
  REFDESK_ZDR       default true: OpenRouter may route the request only to a
                    zero data retention provider. It can be false only when
                    the base URL is on your own network: this computer, a
                    private network address or a .local name

The base URL and model can point anywhere that speaks the OpenAI API, such as
Ollama at http://localhost:11434/v1.
"""
import ipaddress
import os
import re
import sys
from urllib.parse import urlsplit

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "z-ai/glm-5.4"  # chosen on 2026-12-30, with prompt v10 (ADR 0002)
MAX_TOKENS = 10_000  # our own rule: the most a reply can be, reasoning included. The longest useful
                     # one on dev took about 3,500 to reason; one with no limit took 131,071 and said nothing
TEMPERATURE = 0  # the same passages and question give the same answer, as near as the model allows
TRUE, FALSE = {"true", "1", "yes", "on"}, {"false", "0", "no", "off"}
OWN_NETWORK = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "::1/128",  # this computer
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7",  # private networks
    "169.254.0.0/16", "fe80::/10")]  # link-local
NO_ZDR_PROVIDER = re.compile(r"data policy|zero data retention|\bzdr\b|no endpoints", re.I)


class RequestFailed(SystemExit):
    """A request that got no reply. It stops the program with why, unless the caller can go on without."""


class CutOff(RequestFailed):
    """A reply that reached MAX_TOKENS. What there is of it is not used."""


def host_of(url):
    """The host name or address in a URL, or "" if there is none or the URL is malformed."""
    try:
        return (urlsplit(url).hostname or "").rstrip(".")
    except ValueError:
        return ""


def on_own_network(url):
    """Whether a base URL names this computer or another on the private network. Goes by the
    address as written and looks no name up, so any other host name counts as hosted."""
    host = host_of(url)
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a name, not an address
        return host == "localhost" or host.endswith(".local")
    return any(address in network for network in OWN_NETWORK)


def zero_data_retention(base_url):
    """Whether zero data retention is on, from REFDESK_ZDR. Stops if it is off for a hosted model."""
    zdr = os.environ.get("REFDESK_ZDR", "true").strip().lower()
    if zdr not in TRUE | FALSE:
        sys.exit(f"REFDESK_ZDR is {zdr!r}: use true or false.")
    if zdr in FALSE and not on_own_network(base_url):
        sys.exit(f"REFDESK_ZDR is false and REFDESK_BASE_URL is {base_url}: zero data retention can be off only for "
                 "a model on your own network (this computer, a private network address or a .local name).\n"
                 "Stopped. Nothing was sent. Set REFDESK_ZDR=true to use a hosted model.")
    return zdr in TRUE


def settings():
    load_dotenv()  # finds .env from the script's folder upwards; does not override the environment
    key = os.environ.get("REFDESK_API_KEY", "").strip()
    if not key:
        sys.exit("REFDESK_API_KEY is not set. Copy .env.example to .env and add your key.")
    base_url = os.environ.get("REFDESK_BASE_URL", "").strip() or DEFAULT_BASE_URL
    return {
        "base_url": base_url,
        "model": os.environ.get("REFDESK_MODEL", "").strip() or DEFAULT_MODEL,
        "api_key": key,
        "zdr": zero_data_retention(base_url),
    }


def chat(config, system, user):
    """(the model's reply, the provider that served it, its reasoning tokens) for one
    exchange. The provider and reasoning tokens are None where the API does not say.

    With zdr on, every request carries provider: {"zdr": true}. If the API turns
    it down, for instance because no zero retention provider serves the model,
    this stops. It never sends the request again without zdr.
    """
    client = OpenAI(base_url=config["base_url"], api_key=config["api_key"])
    try:
        response = client.chat.completions.create(
            model=config["model"],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            extra_body={"provider": {"zdr": True}} if config["zdr"] else None,
        )
    except APIStatusError as error:
        body = error.body if isinstance(error.body, dict) else {}
        inner = body.get("error") if isinstance(body.get("error"), dict) else body
        detail = inner.get("message") or error.message or str(error)
        if config["zdr"] and (error.status_code == 404 or NO_ZDR_PROVIDER.search(detail)):
            raise RequestFailed(
                f"No zero data retention provider will serve {config['model']} for this request "
                f"({error.status_code}: {detail}).\nStopped. The request was not sent again "
                "without zero data retention. Choose a model with a ZDR provider in REFDESK_MODEL.")
        raise RequestFailed(f"The model request failed ({error.status_code}): {detail}")
    except APIConnectionError as error:
        raise RequestFailed(f"The model could not be reached: {error}")
    if response.choices[0].finish_reason == "length":
        raise CutOff(f"The model's answer was cut off at {MAX_TOKENS:,} tokens, so it is not used. Try again.")
    provider = (response.model_extra or {}).get("provider")
    details = getattr(response.usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None)
    return response.choices[0].message.content or "", provider, reasoning
