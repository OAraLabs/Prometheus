"""Whether a model server counts as the owner's own: one rule for bots, the fallback, prompts and idle work.

llama.cpp, Ollama, LM Studio, vLLM and TensorFold count as local by name. ``openai_compatible`` names a protocol, not a
place: the same setting reaches a box on the desk or a service on the internet, so its address decides.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from prometheus.engine.tool_context import is_private_or_local_host
from prometheus.providers.registry import LOCAL_PROVIDERS

_HOME_SUFFIXES = (".lan", ".home", ".ts.net")
#: The other full stops a host name may be typed with (IDNA); an HTTP client reads each as ".".
_FULL_STOPS = str.maketrans("\u3002\uff0e\uff61", "...")


def is_home_address(url: str | None) -> bool:
    """True when *url* names this computer, a private or tailnet address, or a name only a home network has.

    Judged as written: nothing is looked up. An empty address, or any other name, is not a home address.
    """
    text = (url or "").strip()
    try:
        host = (urlsplit(text if "//" in text else f"//{text}").hostname or "").translate(_FULL_STOPS).rstrip(".")
    except ValueError:
        return False
    if not host:
        return False
    if "." not in host and ":" not in host:
        return True
    return host.endswith(_HOME_SUFFIXES) or is_private_or_local_host(host)


def is_local_provider(provider_name: str | None, address: str | None = None) -> bool:
    """True when *provider_name* counts as the owner's own server (*address*: where it is, a URL or a host).

    ``openai_compatible`` does only at a home *address*. An unknown or missing name does not, and neither does an
    ``openai_compatible`` server whose address is not known.
    """
    name = str(provider_name or "").strip().lower()
    if name == "openai_compatible":
        return is_home_address(address)
    return name in LOCAL_PROVIDERS
