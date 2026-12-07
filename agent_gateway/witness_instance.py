"""What a keeper was started as for a development witness, and the one form an account's mask takes.

The witness start fact crosses the approval store, the approval-remote wire and the money
policy, which the CLI and every session import. So this module imports nothing of the gateway:
the decider that reads Risk (``money_confirmation``) imports from here, never the reverse, and
importing a store or a session does not load the model authority through the decider's
redaction chain (``tests/test_package_boundary.py``).

A development sign-in approves two things at the money boundary and nothing else: a practice
order on a practice instance, and an order for a proven paper account on a paper instance
(ruling ``PAPER-ACCOUNT-TESTS-RUN-UNATTENDED-2026-11-18``). The two are one value,
``WitnessKind``: an instruction, a call, an instance and a decision are a practice one, a paper
one or neither, never both.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

WitnessKind = Literal["practice", "paper"]
WITNESS_KINDS: tuple[WitnessKind, ...] = ("practice", "paper")

# An account, as Risk masks a broker's reference (risk_module ``services/accounts/identity.py``
# ``masked_reference_display``): four stars and the last four of its characters, upper-cased,
# with everything but letters and digits removed (``DU1234567`` is ``****4567``). That function
# also answers a bare ``****`` for a reference of four characters or fewer; that names no
# account, so it is not this form: Risk's ``paper_order.account`` and a paper keeper's one
# account are both read only in the whole form, and an unmasked account number is never taken.
MASKED_ACCOUNT = re.compile(r"\*{4}[A-Z0-9]{4}")


def witness_kind(value: Any) -> WitnessKind | None:
  """``value`` as a witness kind: exactly one of the two words, a string; anything else is None."""

  if type(value) is not str:
    return None
  for kind in WITNESS_KINDS:
    if value == kind:
      return kind
  return None


def masked_account(reference: str) -> str:
  """``reference`` (an account number) masked whole, as Risk masks it; ValueError for any other.

  The gateway's copy of Risk's rule for a reference that is not already masked, for the one
  caller that holds an account number: the isolated launcher, which reads the paper account
  from the file Henry writes and tells the router only this mask (`--risk-paper-account`). A
  reference that leaves four characters or fewer has no whole mask and is refused; the message
  never repeats the reference.
  """

  if type(reference) is not str:
    raise ValueError("an account reference is text")
  kept = re.sub(r"[^A-Z0-9]+", "", reference.strip().upper())
  if len(kept) <= 4:
    raise ValueError("the account reference is too short to be named by its last four characters")
  return f"****{kept[-4:]}"


class WitnessInstance(BaseModel):
  """What a keeper was started as for a development witness: the router's start arguments.

  ``kind`` is ``practice`` (`--risk-practice-broker`) or ``paper`` (`--risk-paper-broker`). A
  paper instance also names the one account it was started for, masked as Risk masks it
  (`--risk-paper-account`, which the isolated launcher takes from the file Henry writes): a
  development sign-in approves an order there for that account and no other. One value, so a
  keeper is never both kinds, and a practice instance names no account.
  """

  model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

  kind: WitnessKind
  paper_account: str | None = None

  @model_validator(mode="after")
  def _a_paper_instance_names_its_one_account(self) -> WitnessInstance:
    if self.kind == "paper":
      if self.paper_account is None or MASKED_ACCOUNT.fullmatch(self.paper_account) is None:
        raise ValueError("a paper instance names its one account, masked: four stars and its last four characters")
    elif self.paper_account is not None:
      raise ValueError("only a paper instance names an account")
    return self
