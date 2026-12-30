"""Whether a model server counts as the owner's own: one rule for bots, the fallback, prompts and idle work.

llama.cpp, Ollama, LM Studio, vLLM and TensorFold count as local by name. ``openai_compatible`` names a protocol, not a
place: the same setting reaches a box on the desk or a service on the internet, so its address decides.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

from prometheus.engine.tool_context import _LOCAL_SUFFIXES, is_private_or_local_host
from prometheus.providers.registry import LOCAL_PROVIDERS

_HOME_SUFFIXES = (".lan", ".home", ".ts.net")
#: The other full stops a host name may be typed with (IDNA); an HTTP client reads each as ".".
_FULL_STOPS = str.maketrans("\u3002\uff0e\uff61", "...")


def host_of(url: str | None) -> str:
    """The host *url* names, with or without a scheme; "" when it names none or cannot be read."""
    text = (url or "").strip()
    try:
        parts = urlsplit(text if "//" in text else f"//{text}")
        typed = parts.netloc.rpartition("@")[2]
        if typed.count(":") > 1 and not typed.startswith("["):
            # An IPv6 address typed without brackets: the parser stops at its first colon, as if a port followed.
            ipaddress.ip_address(typed)
            return typed.lower()
        return (parts.hostname or "").translate(_FULL_STOPS).rstrip(".")
    except ValueError:
        return ""


#: IPv6 ranges that carry an IPv4 address to wherever it is (6to4, Teredo, local-use NAT64): never a home address.
#: Listed here because which of them ``ipaddress`` calls private differs between Python releases.
_NOT_HOME_V6 = tuple(ipaddress.IPv6Network(net) for net in ("2002::/16", "2001::/32", "64:ff9b:1::/48"))


def _numeric_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The IP address *host* stands for, in any form a connection reads (``127.0.0.1``, ``127.1``, ``2130706433``,
    ``0x7f000001``, ``::1``), or None for a name."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def is_home_address(url: str | None) -> bool:
    """True when *url* names this computer, a private or tailnet address, or a name only a home network has.

    Judged as written: nothing is looked up. A numeric address is judged by the address it stands for, however it is
    written (``2130706433`` is 127.0.0.1). An empty address, or any other name, is not a home address.
    """
    host = host_of(url)
    if not host:
        return False
    address = _numeric_address(host)
    if address is not None:
        if isinstance(address, ipaddress.IPv6Address) and any(address in net for net in _NOT_HOME_V6):
            return False
        # ``is_private_or_local_host`` is there to refuse, so it answers True when unsure. Here True grants something:
        # it is asked only about an address, and never about one the whole internet can reach.
        return not address.is_global and is_private_or_local_host(str(address))
    if "." not in host and ":" not in host:
        return True
    return host.endswith(_HOME_SUFFIXES + _LOCAL_SUFFIXES)


def is_local_provider(provider_name: str | None, address: str | None = None) -> bool:
    """True when *provider_name* counts as the owner's own server (*address*: where it is, a URL or a host).

    ``openai_compatible`` does only at a home *address*. An unknown or missing name does not, and neither does an
    ``openai_compatible`` server whose address is not known.
    """
    name = str(provider_name or "").strip().lower()
    if name == "openai_compatible":
        return is_home_address(address)
    return name in LOCAL_PROVIDERS
