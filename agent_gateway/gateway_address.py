"""Where the gateway is: one environment name, one reader.

The origin of the gateway a process talks to is one fact, so it has one
environment name -- ``GATEWAY_BASE_URL`` -- and this module is the only place
that reads it or spells its default. A caller that just needs the address calls
:func:`gateway_base_url`. A caller that owns a richer precedence ladder (the
CLI's ``--base-url`` > environment > saved config > default) takes the
environment rung from :func:`configured_gateway_base_url` and the last rung from
:data:`DEFAULT_GATEWAY_BASE_URL`, so the ladder stays the caller's and the name
and the default stay here.

A second name for this fact sends a run to a gateway nobody chose, silently:
`docs/closed/gateway-address-one-name-one-resolver.md`.

Which certificates a client trusts for that origin is the same kind of fact, and
:func:`gateway_ca_bundle` / :func:`gateway_tls_verify` are its one rule: an
explicit ``HANK_CA_BUNDLE`` first, then the Office dev certificates for an HTTPS
loopback gateway, else the system store.
"""

from __future__ import annotations

import ipaddress
import os
import ssl
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse


GATEWAY_BASE_URL_ENV = "GATEWAY_BASE_URL"
DEFAULT_GATEWAY_BASE_URL = "https://localhost:8000"
GATEWAY_CA_BUNDLE_ENV = "HANK_CA_BUNDLE"


def configured_gateway_base_url(
  environ: Mapping[str, str] | None = None,
) -> str | None:
  """Return the configured gateway origin, or None when none is configured."""

  source = os.environ if environ is None else environ
  raw = (source.get(GATEWAY_BASE_URL_ENV) or "").strip()
  if not raw:
    return None
  # A configured-but-malformed origin -- "/" or "///" -- must stay visible to
  # the caller's own base-URL validator. Normalising it to None would make it
  # indistinguishable from unset, and the caller would fall through to
  # DEFAULT_GATEWAY_BASE_URL and drive the shared pair with no error, which is
  # the failure this module exists to remove.
  return raw.rstrip("/") or raw


def gateway_base_url(environ: Mapping[str, str] | None = None) -> str:
  """Return the origin of the gateway this process talks to."""

  return configured_gateway_base_url(environ) or DEFAULT_GATEWAY_BASE_URL


def is_loopback_base_url(base_url: str) -> bool:
  hostname = urlparse(base_url.strip()).hostname
  if hostname is None:
    return False
  normalized = hostname.rstrip(".").lower()
  if normalized == "localhost":
    return True
  try:
    return ipaddress.ip_address(normalized).is_loopback
  except ValueError:
    return False


def gateway_ca_bundle(base_url: str, environ: Mapping[str, str] | None = None) -> str | None:
  """The CA file a client of this gateway trusts, or None for the system store."""

  source = os.environ if environ is None else environ
  configured = source.get(GATEWAY_CA_BUNDLE_ENV, "").strip()
  if configured:
    return configured
  if urlparse(base_url).scheme == "https" and is_loopback_base_url(base_url):
    # The Office dev-cert tool issues `localhost.crt` from `ca.crt`; a
    # CA-issued leaf is not a trust anchor (Node rejects it outright, OpenSSL
    # only tolerates it), so the CA is the bundle when it is installed.
    certs = Path.home() / ".office-addin-dev-certs"
    for name in ("ca.crt", "localhost.crt"):
      local_ca = certs / name
      if local_ca.is_file():
        return str(local_ca)
  return None


def gateway_tls_verify(
  base_url: str, environ: Mapping[str, str] | None = None,
) -> bool | ssl.SSLContext:
  """The `verify=` value for an httpx client of this gateway."""

  bundle = gateway_ca_bundle(base_url, environ)
  if bundle is None:
    return True
  context = ssl.create_default_context(cafile=bundle)
  # A loopback gateway serves the Office Developer CA's localhost.crt, a chain with no
  # RFC 5280 key identifiers, which Python 3.13's default VERIFY_X509_STRICT requires;
  # strict exists to reject non-conformant public chains and stays on for any remote
  # origin, explicit bundle or system trust.
  if is_loopback_base_url(base_url):
    context.verify_flags &= ~ssl.VERIFY_X509_STRICT
  return context
