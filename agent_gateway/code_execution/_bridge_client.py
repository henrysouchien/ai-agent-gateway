"""One stdlib-only hank client over an injected transport.

Shipped as source in the cell preamble. The kernel keeps one session-sticky
`HankBridge` and binds each cell's transport and immutable token; every call
goes through the same codec, correlation and error handling.
"""
import ast as _hank_ast
import asyncio as _hank_asyncio
import contextvars as _hank_contextvars
import math as _hank_math
import operator as _hank_operator
import os as _hank_os
import re as _hank_re
import secrets as _hank_secrets
import threading as _hank_threading
import importlib as _hank_importlib
from collections import deque as _hank_deque
from collections.abc import Mapping as _HankMapping
from copy import deepcopy as _hank_deepcopy
from operator import index as _hank_index
from typing import Any as _HankAny, Protocol as _HankProtocol, SupportsIndex as _HankSupportsIndex

try:
  _hank_codec = _hank_importlib.import_module("_hank_frame_codec")
except ImportError:
  _hank_codec = _hank_importlib.import_module("agent_gateway.code_execution._frame_codec")

# True while an `acall` waits on the host: the transport pauses the cell clock.
_HANK_PAUSES_CELL = _hank_contextvars.ContextVar("_HANK_PAUSES_CELL", default=False)


class _HankTransport(_HankProtocol):
  def exchange(self, payload: dict[str, _HankAny], /) -> dict[str, _HankAny]: ...



class HankBridgeError(Exception):
  """A host error frame, with optional recovery usable via hank.call(exc.next_call)."""

  def __init__(self, code, message="", next_call=None):
    super().__init__(f"{code}: {message}" if message else str(code))
    self.code = code
    self.message = message
    self.next_call = next_call


_HankPath = tuple[str | int | dict[str, list[int]], ...]
_HankLineage = tuple[str, tuple[str, ...], _HankPath]
_HankSlot = tuple[object, _HankLineage] | None


class _HankRefDict(dict):
  """A live producer object with an original operand reference per slot."""
  __slots__ = ("_hank_lineage", "_hank_slots", "_hank_original")
  _hank_lineage: _HankLineage | None
  _hank_slots: dict[object, _HankSlot]
  _hank_original: bool

  def __copy__(self) -> "_HankRefDict":
    carrier = type(self)()
    dict.update(carrier, self)
    carrier._hank_lineage = self._hank_lineage
    carrier._hank_original = self._hank_original
    carrier._hank_slots = self._hank_slots.copy()
    return carrier

  def __deepcopy__(self, memo: dict[int, object]) -> "_HankRefDict":
    carrier = type(self)()
    memo[id(self)] = carrier
    for key, child in self.items():
      copied_key = _hank_deepcopy(key, memo)
      copied_child = _hank_deepcopy(child, memo)
      dict.__setitem__(carrier, copied_key, copied_child)
      slot = self._hank_slots.get(key)
      carrier._hank_slots[copied_key] = (
        (copied_child, _hank_deepcopy(slot[1], memo))
        if slot is not None and child is slot[0] else None
      )
    carrier._hank_lineage = _hank_deepcopy(self._hank_lineage, memo)
    carrier._hank_original = self._hank_original
    return carrier

  def __reduce_ex__(self, protocol: _HankSupportsIndex, /):
    # Serialize origins, not a second operand tree: scalars need not retain
    # their identity through pickle, even when referenced more than once.
    origins: dict[object, _HankLineage | None] = {}
    for key, child in self.items():
      slot = self._hank_slots.get(key)
      origins[key] = slot[1] if slot is not None and child is slot[0] else None
    state = self._hank_lineage, self._hank_original, origins
    return type(self), (), state, None, iter(self.items())

  def __setstate__(
    self, state: tuple[_HankLineage | None, bool, dict[object, _HankLineage | None]],
  ) -> None:
    self._hank_lineage, self._hank_original, origins = state
    # A number pickles as its plain value; its original slot remembers it again.
    slots: dict[object, _HankSlot] = {}
    for key, origin in origins.items():
      if origin is None:
        slots[key] = None
        continue
      child = _hank_scalar(self[key], origin)
      dict.__setitem__(self, key, child)
      slots[key] = (child, origin)
    self._hank_slots = slots

  def __init__(self, *args, **kwargs):
    if not hasattr(self, "_hank_slots"):
      self._hank_lineage = None
      self._hank_slots = {}
      self._hank_original = False
    self.update(*args, **kwargs)

  def __setitem__(self, key, value):
    dict.__setitem__(self, key, value)
    self._hank_slots[key] = None
    self._hank_original = False

  def __delitem__(self, key):
    dict.__delitem__(self, key)
    self._hank_slots.pop(key, None)
    self._hank_original = False

  def update(self, other=(), /, **kwargs):
    if hasattr(other, "keys"):
      for key in other.keys():
        self[key] = other[key]
    else:
      for key, value in other:
        self[key] = value
    for key, value in kwargs.items():
      self[key] = value

  def setdefault(self, key, default=None, /):
    if key not in self:
      self[key] = default
    return self[key]

  def pop(self, key, /, *default):
    if key not in self:
      return dict.pop(self, key, *default)
    value = dict.pop(self, key, *default)
    self._hank_slots.pop(key, None)
    self._hank_original = False
    return value

  def popitem(self):
    key, value = dict.popitem(self)
    self._hank_slots.pop(key, None)
    self._hank_original = False
    return key, value

  def clear(self):
    dict.clear(self)
    self._hank_slots.clear()
    self._hank_original = False

  def __ior__(self, other):
    self.update(other)
    return self


class _HankRefList(list):
  """A live producer array; slot references move with their original operands."""
  __slots__ = ("_hank_lineage", "_hank_slots", "_hank_original")
  _hank_lineage: _HankLineage | None
  _hank_slots: list[_HankSlot]
  _hank_original: bool

  def __copy__(self) -> "_HankRefList":
    carrier = type(self)(self)
    carrier._hank_lineage = self._hank_lineage
    carrier._hank_original = self._hank_original
    carrier._hank_slots = self._hank_slots.copy()
    return carrier

  def __deepcopy__(self, memo: dict[int, object]) -> "_HankRefList":
    carrier = type(self)()
    memo[id(self)] = carrier
    list.extend(carrier, (_hank_deepcopy(child, memo) for child in self))
    carrier._hank_slots = [
      (copied_child, _hank_deepcopy(slot[1], memo))
      if slot is not None and child is slot[0] else None
      for child, copied_child, slot in zip(self, carrier, self._hank_slots)
    ]
    carrier._hank_lineage = _hank_deepcopy(self._hank_lineage, memo)
    carrier._hank_original = self._hank_original
    return carrier

  def __reduce_ex__(self, protocol: _HankSupportsIndex, /):
    origins = [
      slot[1] if slot is not None and child is slot[0] else None
      for child, slot in zip(self, self._hank_slots)
    ]
    state = self._hank_lineage, self._hank_original, origins
    return type(self), (), state, iter(self)

  def __setstate__(
    self, state: tuple[_HankLineage | None, bool, list[_HankLineage | None]],
  ) -> None:
    self._hank_lineage, self._hank_original, origins = state
    # A number pickles as its plain value; its original slot remembers it again.
    slots: list[_HankSlot] = []
    for index, origin in enumerate(origins[:len(self)]):
      if origin is None:
        slots.append(None)
        continue
      child = _hank_scalar(list.__getitem__(self, index), origin)
      list.__setitem__(self, index, child)
      slots.append((child, origin))
    self._hank_slots = slots

  def __init__(self, values=()):
    list.__init__(self, values)
    self._hank_lineage = None
    self._hank_slots = [None] * len(self)
    self._hank_original = False

  def __getitem__(self, key):
    value = list.__getitem__(self, key)
    if not isinstance(key, slice):
      return value
    slots = self._hank_slots[key]
    for index, child in enumerate(value):
      if slots[index] is None:
        origin = _hank_origin(child)
        if origin is not None:
          slots[index] = (child, origin)
    lineage = _hank_slice_lineage(self, key, value, slots)
    carrier = _HankRefList(value)
    carrier._hank_lineage = lineage
    carrier._hank_original = lineage is not None
    carrier._hank_slots = slots
    return carrier

  def __setitem__(self, key, value):
    if isinstance(key, slice):
      slots = list(value._hank_slots) if isinstance(value, _HankRefList) else None
      value = list(value)
      list.__setitem__(self, key, value)
      self._hank_slots[key] = [None] * len(value) if slots is None else slots
    else:
      key = _hank_index(key)
      list.__setitem__(self, key, value)
      self._hank_slots[key] = None
    self._hank_original = False

  def __delitem__(self, key):
    key = key if isinstance(key, slice) else _hank_index(key)
    list.__delitem__(self, key)
    del self._hank_slots[key]
    self._hank_original = False

  def append(self, value):
    list.append(self, value)
    self._hank_slots.append(None)
    self._hank_original = False

  def extend(self, values):
    if isinstance(values, _HankRefList):
      slots = list(values._hank_slots)
      list.extend(self, values)
      self._hank_slots.extend(slots)
      self._hank_original = False
    else:
      for value in values:
        self.append(value)

  def insert(self, index, value):
    index = _hank_index(index)
    list.insert(self, index, value)
    self._hank_slots.insert(index, None)
    self._hank_original = False

  def pop(self, index: _HankSupportsIndex = -1, /):
    index = _hank_index(index)
    value = list.pop(self, index)
    self._hank_slots.pop(index)
    self._hank_original = False
    return value

  def remove(self, value):
    del self[self.index(value)]

  def clear(self):
    list.clear(self)
    self._hank_slots.clear()
    self._hank_original = False

  def reverse(self):
    list.reverse(self)
    self._hank_slots.reverse()
    self._hank_original = False

  def sort(self, *, key=None, reverse=False):
    operands = list(zip(self, self._hank_slots))
    # Native sort still empties this list during callbacks and owns mutation errors.
    list.__setitem__(self, slice(None), operands)
    self._hank_original = False
    try:
      list.sort(self, key=lambda operand: operand[0] if key is None else key(operand[0]), reverse=reverse)
    finally:
      operands = list.__getitem__(self, slice(None))
      list.__setitem__(self, slice(None), [operand[0] for operand in operands])
      self._hank_slots = [operand[1] for operand in operands]

  def __iadd__(self, values):
    self.extend(values)
    return self

  def __imul__(self, count):
    count = _hank_index(count)
    list.__imul__(self, count)
    self._hank_slots *= count
    self._hank_original = False
    return self


class _HankInput(dict):
  """One selected operand; publication checks that its live value is unchanged."""
  __slots__ = ("_hank_operand",)
  _hank_operand: object

  @classmethod
  def _hank_reconstruct(cls) -> "_HankInput":
    carrier = dict.__new__(cls)
    carrier._hank_operand = object()
    return carrier

  def __copy__(self) -> "_HankInput":
    carrier = self._hank_reconstruct()
    dict.update(carrier, self)
    carrier._hank_operand = self._hank_operand
    return carrier

  def __deepcopy__(self, memo: dict[int, object]) -> "_HankInput":
    carrier = self._hank_reconstruct()
    memo[id(self)] = carrier
    original = "value" in self and self["value"] is self._hank_operand
    for key, child in self.items():
      dict.__setitem__(carrier, _hank_deepcopy(key, memo), _hank_deepcopy(child, memo))
    if original:
      carrier._hank_operand = carrier["value"]
    return carrier

  def __reduce_ex__(self, protocol: _HankSupportsIndex, /):
    original = "value" in self and self["value"] is self._hank_operand
    return self._hank_reconstruct, (), original, None, iter(self.items())

  def __setstate__(self, original: bool) -> None:
    self._hank_operand = self["value"] if original else object()

  def __init__(self, **reference):
    dict.__init__(self, reference)
    self._hank_operand = reference["value"]


# --- Numbers that remember the tool result they were read from ---------------
#
# A number a cell reads out of a tool result is an `int` or `float` that also
# remembers its trail: the call and path it was read at and, through + - * /
# // % **, unary minus, abs and round (so sum, min and max), the operation and
# its operands. float(), int(), math, numpy, pandas, Decimal, and a typed float
# on the left of a remembered int return the plain number. Nothing raises
# because a trail is missing: a number without one counts as typed.
#
# Trail nodes are immutable tuples:
#   ("in", nested_call_id, source_refs, path, value)  read from a tool result
#   ("typed", value)                                  typed in the cell
#   ("op", symbol, operands, size, count)             an operation over trails
#   ("many", sum_only, count, rows)                   a summary past the bound
# `size` counts a tree's nodes, `count` its operands, summarized ones included.

# A number keeps at most this many operands and operations; past it, the set of
# rows it came from and a description ("sum of 120 values") stand in for them.
_HANK_TRAIL_NODES = 64
# Formatted texts not yet written; past this the oldest is forgotten.
_HANK_PENDING_FIGURES = 4096
_HANK_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "//": 2, "%": 2, "neg": 3, "**": 4}
_HANK_POWERS_OF_TEN = frozenset(
  [10 ** exponent for exponent in range(19)] + [float(f"1e{exponent}") for exponent in range(-12, 19)]
)


def _hank_trail(value: object) -> tuple | None:
  return getattr(value, "_hank_trail", None) if isinstance(value, _HankNumber) else None


def _hank_builtin(value):
  """The built-in number a remembering number stands for; any other value as it is."""
  if isinstance(value, _HankFloat):
    return float(value)
  if isinstance(value, _HankInt):
    return int(value)
  return value


def _hank_operand(value) -> tuple | None:
  """A binary operand's trail node, or None for a value no trail follows."""
  trail = _hank_trail(value)
  if trail is not None:
    return trail
  if type(value) is bool:
    return ("typed", int(value))
  if isinstance(value, _HankNumber) or type(value) is int or type(value) is float:
    return ("typed", _hank_builtin(value))
  return None


def _hank_size(node: tuple) -> int:
  return node[3] if node[0] == "op" else max(1, len(node[2])) if node[0] == "expr" else 1


def _hank_count(node: tuple) -> int:
  return node[4] if node[0] == "op" else node[2] if node[0] == "many" else max(1, len(node[2])) if node[0] == "expr" else 1


def _hank_summary(node: tuple) -> tuple:
  """The rows a trail came from, with its operands reduced to a count."""
  rows: set[tuple] = set()
  sum_only = True
  stack = [node]
  while stack:
    current = stack.pop()
    if current[0] == "in":
      rows.add((current[1], current[2]))
    elif current[0] == "expr":
      rows.update((inp[1], inp[2]) for inp in current[2])
      sum_only = False
    elif current[0] == "many":
      rows.update(current[3])
      sum_only = sum_only and current[1]
    elif current[0] == "op":
      sum_only = sum_only and current[1] == "+"
      stack.extend(current[2])
  return ("many", sum_only, _hank_count(node), frozenset(rows))


def _hank_operation(symbol: str, operands: tuple) -> tuple:
  size = 1 + sum(_hank_size(operand) for operand in operands)
  node = ("op", symbol, operands, size, sum(_hank_count(operand) for operand in operands))
  # A summarized sum stays one: adding a number to it adds to its count.
  summed = symbol == "+" and any(operand[0] == "many" and operand[1] for operand in operands) and all(
    operand[0] in ("in", "typed") or (operand[0] == "many" and operand[1]) for operand in operands
  )
  return _hank_summary(node) if summed or size > _HANK_TRAIL_NODES else node


def _hank_number(value, trail: tuple):
  """`value` as a remembering number; a value of any other type stays as it is."""
  if type(value) is float:
    number: _HankNumber = _HankFloat(value)
  elif type(value) is int:
    number = _HankInt(value)
  else:
    return value
  number._hank_trail = trail
  return number


def _hank_scalar(value, lineage: _HankLineage):
  """A tool result's int or float, remembering the call and path it was read at."""
  if type(value) is float or type(value) is int:
    nested_call_id, source_refs, path = lineage
    return _hank_number(value, ("in", nested_call_id, source_refs, path, value))
  return value


def _hank_binary(symbol: str, function, left, right):
  left_node = _hank_operand(left)
  right_node = _hank_operand(right)
  if left_node is None or right_node is None:
    return NotImplemented
  # Plain operands: the result, and any error, are exactly the plain ones.
  result = function(_hank_builtin(left), _hank_builtin(right))
  if left_node[0] == "typed" and right_node[0] == "typed":
    return result
  if symbol == "+" and left_node[0] == "typed" and left_node[1] == 0:
    return _hank_number(result, right_node)  # sum()'s start adds nothing
  return _hank_number(result, _hank_operation(symbol, (left_node, right_node)))


def _hank_unary(symbol: str, result, value, extra: tuple = ()):
  trail = _hank_trail(value)
  if trail is None:
    return result
  return _hank_number(result, _hank_operation(symbol, (trail, *extra)))


class _HankNumber:
  """What both remembering numbers share: arithmetic, formatting, copying."""
  __slots__ = ()
  _hank_base: _HankAny
  _hank_trail: tuple

  def __add__(self, other):
    return _hank_binary("+", _hank_operator.add, self, other)

  def __radd__(self, other):
    return _hank_binary("+", _hank_operator.add, other, self)

  def __sub__(self, other):
    return _hank_binary("-", _hank_operator.sub, self, other)

  def __rsub__(self, other):
    return _hank_binary("-", _hank_operator.sub, other, self)

  def __mul__(self, other):
    return _hank_binary("*", _hank_operator.mul, self, other)

  def __rmul__(self, other):
    return _hank_binary("*", _hank_operator.mul, other, self)

  def __truediv__(self, other):
    return _hank_binary("/", _hank_operator.truediv, self, other)

  def __rtruediv__(self, other):
    return _hank_binary("/", _hank_operator.truediv, other, self)

  def __floordiv__(self, other):
    return _hank_binary("//", _hank_operator.floordiv, self, other)

  def __rfloordiv__(self, other):
    return _hank_binary("//", _hank_operator.floordiv, other, self)

  def __mod__(self, other):
    return _hank_binary("%", _hank_operator.mod, self, other)

  def __rmod__(self, other):
    return _hank_binary("%", _hank_operator.mod, other, self)

  def __pow__(self, other, mod=None):
    if mod is not None:
      return pow(_hank_builtin(self), _hank_builtin(other), mod)
    return _hank_binary("**", _hank_operator.pow, self, other)

  def __rpow__(self, other, mod=None):
    if mod is not None:
      return pow(_hank_builtin(other), _hank_builtin(self), mod)
    return _hank_binary("**", _hank_operator.pow, other, self)

  def __neg__(self):
    return _hank_unary("neg", -_hank_builtin(self), self)

  def __pos__(self):
    return self

  def __abs__(self):
    return _hank_unary("abs", abs(_hank_builtin(self)), self)

  def __round__(self, ndigits=None):
    if ndigits is None:
      return _hank_unary("round", round(_hank_builtin(self)), self)
    result = round(_hank_builtin(self), ndigits)
    return _hank_unary("round", result, self, (("typed", _hank_index(ndigits)),))

  # str(x) and repr(x) are one text for int and float alike.
  def __repr__(self):
    text = self._hank_base.__repr__(_hank_builtin(self))
    _HANK_FIGURES.note(self, text)
    return text

  __str__ = __repr__

  def __format__(self, spec):
    text = self._hank_base.__format__(_hank_builtin(self), spec)
    _HANK_FIGURES.note(self, text)
    return text

  def __copy__(self):
    return self

  def __deepcopy__(self, memo):
    return self

  def __reduce_ex__(self, protocol):
    # Pickled as the plain number, so any process can load it.
    return self._hank_base, (_hank_builtin(self),)


class _HankFloat(_HankNumber, float):
  __slots__ = ("_hank_trail",)
  _hank_base = float


class _HankInt(_HankNumber, int):
  # An int subclass cannot declare slots; the trail is kept in the instance dict.
  _hank_base = int


# They name the built-in type they stand for, so `type(x).__name__`, the
# kernel's state map and every error message read `float` and `int`.
_HankFloat.__name__ = _HankFloat.__qualname__ = "float"
_HankInt.__name__ = _HankInt.__qualname__ = "int"


def _hank_finite(value) -> bool:
  return type(value) is int or _hank_math.isfinite(value)


def _hank_restates(node: tuple) -> bool:
  """One row's number times or over powers of ten: that row's figure restated."""
  while node[0] == "op" and node[1] in ("*", "/"):
    left, right = node[2]
    if right[0] == "typed" and right[1] in _HANK_POWERS_OF_TEN:
      node = left
    elif node[1] == "*" and left[0] == "typed" and left[1] in _HANK_POWERS_OF_TEN:
      node = right
    else:
      return False
  return node[0] == "in"


def _hank_name(index: int) -> str:
  name = ""
  index += 1
  while index:
    index, letter = divmod(index - 1, 26)
    name = chr(97 + letter) + name
  return name


def _hank_expr_precedence(template: str) -> int:
  """Outermost precedence of a rendered expression template, or 0 for prose summaries."""
  if template.startswith(("sum of ", "computation over ")):
    return 0
  try:
    node = _hank_ast.parse(template, mode="eval").body
  except SyntaxError:
    return 0
  if isinstance(node, _hank_ast.BinOp):
    if isinstance(node.op, (_hank_ast.Add, _hank_ast.Sub)):
      return _HANK_PRECEDENCE["+"]
    if isinstance(node.op, (_hank_ast.Mult, _hank_ast.Div, _hank_ast.FloorDiv, _hank_ast.Mod)):
      return _HANK_PRECEDENCE["*"]
    if isinstance(node.op, _hank_ast.Pow):
      return _HANK_PRECEDENCE["**"]
    return 0
  if isinstance(node, _hank_ast.UnaryOp) and isinstance(node.op, _hank_ast.USub):
    return _HANK_PRECEDENCE["neg"]
  return 5


class _HankExpression:
  """One trail written as an expression over named inputs and typed numbers."""

  def __init__(self) -> None:
    self.names: dict[tuple, str] = {}
    self.inputs: list[dict[str, _HankAny]] = []
    self.typed: list[int | float] = []

  def _input(self, key: tuple, nested_call_id, source_refs, path, value) -> str:
    name = self.names.get(key)
    if name is None:
      name = self.names[key] = _hank_name(len(self.names))
      self.inputs.append({
        "name": name, "nested_call_id": nested_call_id, "source_refs": list(source_refs),
        "path": None if path is None else list(path), "value": value,
      })
    return name

  def render(self, node: tuple, typed: bool = True) -> tuple[str, int]:
    """The node's text and the precedence of its outermost operation."""
    kind = node[0]
    if kind == "in":
      return self._input(node[:4], node[1], node[2], node[3], node[4]), 5
    if kind == "expr":
      template, expr_inputs, expr_typed, outer_prec = node[1], node[2], node[3], node[4]
      if typed:
        self.typed.extend(expr_typed)
      name_map: dict[str, str] = {}
      for orig_name, call_id, refs, path, val in expr_inputs:
        key = ("in", call_id, refs, path, val) if path is not None else ("row", call_id, refs)
        name_map[orig_name] = self._input(key, call_id, refs, path, val)
      rendered_expr = _hank_re.sub(
        r"\b[a-z]+\b",
        lambda match: name_map.get(match.group(0), match.group(0)),
        template,
      )
      return rendered_expr, outer_prec
    if kind == "typed":
      if typed:
        self.typed.append(node[1])
      return repr(node[1]), 5 if node[1] >= 0 else _HANK_PRECEDENCE["neg"]
    if kind == "many":
      names = [
        self._input(("row", call, refs), call, refs, None, None)
        for call, refs in sorted(node[3], key=repr)
      ]
      described = "sum of" if node[1] else "computation over"
      return f"{described} {node[2]} values of {', '.join(names)}", 0
    symbol, operands = node[1], node[2]
    if symbol in ("abs", "round"):
      arguments = [self.render(operands[0])[0], *(self.render(extra, False)[0] for extra in operands[1:])]
      return f"{symbol}({', '.join(arguments)})", 5
    precedence = _HANK_PRECEDENCE[symbol]
    if symbol == "neg":
      text, inner = self.render(operands[0])
      return "-" + (f"({text})" if inner <= precedence else text), precedence
    left, left_precedence = self.render(operands[0])
    right, right_precedence = self.render(operands[1])
    if left_precedence < precedence or (symbol == "**" and left_precedence == precedence):
      left = f"({left})"
    if right_precedence < precedence or (right_precedence == precedence and symbol != "**"):
      right = f"({right})"
    return f"{left} {symbol} {right}", precedence


def _hank_figure(value, text: str) -> dict[str, _HankAny] | None:
  """The figure a written number declares; None for a number read unchanged or typed."""
  trail = _hank_trail(value)
  if trail is None or trail[0] == "in":
    return None
  plain = _hank_builtin(value)
  expression = _HankExpression()
  rendered, _precedence = expression.render(trail)
  numbers = [plain, *expression.typed, *(row["value"] for row in expression.inputs if row["value"] is not None)]
  if not all(_hank_finite(number) for number in numbers):
    return None
  return {
    "kind": "restatement" if _hank_restates(trail) else "computed",
    "text": text, "value": plain, "expression": rendered,
    "inputs": expression.inputs, "typed": expression.typed,
  }


class _HankFigures:
  """Remembering numbers the running cell formatted, and those whose text it wrote.

  A number notes each text it is formatted to; a text the cell then writes
  (stdout or a display) confirms it. The first `MAX_CELL_FIGURES` distinct
  figures are kept in the order written; the rest are counted.
  """

  def __init__(self) -> None:
    self._lock = _hank_threading.Lock()
    self._open = False
    self._pending: _hank_deque[tuple[_HankNumber, str]] = _hank_deque(maxlen=_HANK_PENDING_FIGURES)
    self._figures: list[dict[str, _HankAny]] = []
    self._seen: set[tuple] = set()
    self._more = 0

  def begin(self) -> None:
    with self._lock:
      self._open = True
      self._pending.clear()
      self._figures, self._seen, self._more = [], set(), 0

  def note(self, number: _HankNumber, text: str) -> None:
    trail = _hank_trail(number)
    if not self._open or trail is None or trail[0] == "in" or not text.strip():
      return
    with self._lock:
      if self._open:
        self._pending.append((number, text))

  def written(self, text: str) -> None:
    if not self._pending:
      return
    with self._lock:
      waiting = list(self._pending)
      self._pending.clear()
      for number, noted in waiting:
        if noted in text:
          self._confirm(number, noted.strip())
        else:
          self._pending.append((number, noted))

  def _confirm(self, number: _HankNumber, text: str) -> None:
    key = (text, _hank_trail(number))
    if key in self._seen:
      return
    self._seen.add(key)
    figure = _hank_figure(number, text)
    if figure is None:
      return
    if len(self._figures) < _hank_codec.MAX_CELL_FIGURES:
      self._figures.append(figure)
    else:
      self._more += 1

  def end(self) -> tuple[list[dict[str, _HankAny]], int]:
    """Close the cell's notes; its written figures and the count past the bound."""
    with self._lock:
      figures, more = self._figures, self._more
      self._open = False
      self._pending.clear()
      self._figures, self._seen, self._more = [], set(), 0
    return figures, more


_HANK_FIGURES = _HankFigures()

# One printf-style conversion: `%`, an optional `(key)`, flags, width,
# precision (`*` takes an operand), a length modifier and the conversion.
_HANK_PERCENT_SPEC = _hank_re.compile(
  r"%(?:\((?P<key>[^)]*)\))?(?P<flags>[#0\- +]*)(?P<width>\*|\d+)?"
  r"(?:\.(?P<precision>\*|\d*))?[hlL]?(?P<kind>[diouxXeEfFgGcrsa%])"
)


def _hank_percent(template, values):
  """`template % values` for a cell's literal template, noting each number it formats.

  The kernel rewrites `"..." % values` to this call; the text, and any error,
  are exactly those of the `%` operator, which never calls the operand's own
  formatting for `%d`, `%f`, `%e` or `%g`. `%s` and `%r` note through it.
  """
  text = template % values
  if _HANK_FIGURES._open:
    try:
      _hank_note_percent(template, values)
    except (TypeError, ValueError, IndexError, KeyError):
      pass  # a template this walk reads differently from `%` only goes unnoted
  return text


def _hank_note_percent(template: str, values: _HankAny) -> None:
  positional = values if isinstance(values, tuple) else (values,)
  index = 0
  for match in _HANK_PERCENT_SPEC.finditer(template):
    kind = match["kind"]
    if kind == "%":
      continue
    width, precision = match["width"], match["precision"]
    if width == "*":
      width, index = str(_hank_index(positional[index])), index + 1
    if precision == "*":
      precision, index = str(_hank_index(positional[index])), index + 1
    if match["key"] is not None:
      if not isinstance(values, _HankMapping):
        return  # `%` read keys from an object that is not a Mapping; left unnoted
      value = values[match["key"]]
    else:
      value, index = positional[index], index + 1
    if kind in "sra" or _hank_trail(value) is None:
      continue
    spec = "%" + match["flags"] + (width or "") + ("" if precision is None else "." + precision) + kind
    _HANK_FIGURES.note(value, spec % (value,))


def _hank_origin(value: object) -> _HankLineage | None:
  """Only an intact original container can stand for its whole producer value."""
  if not isinstance(value, (_HankRefDict, _HankRefList)) or not value._hank_original:
    return None
  slots = value._hank_slots
  if len(value) != len(slots):
    return None
  pairs = (
    ((child, value._hank_slots.get(key)) for key, child in value.items())
    if isinstance(value, _HankRefDict) else zip(value, value._hank_slots)
  )
  for child, slot in pairs:
    if slot is None or child is not slot[0]:
      return None
    if isinstance(child, (_HankRefDict, _HankRefList)) and _hank_origin(child) is None:
      return None
  return value._hank_lineage


def _hank_slot_origin(value: object, slot: _HankSlot) -> _HankLineage | None:
  """Membership never sources a replacement; a moved carrier owns its origin."""
  if isinstance(value, (_HankRefDict, _HankRefList)):
    lineage = _hank_origin(value)
    if lineage is None:
      return None
    return slot[1] if slot is not None and value is slot[0] else lineage
  return slot[1] if slot is not None and value is slot[0] else None


def _hank_slice_lineage(
  container: _HankRefList, key: slice, values: list[object], slots: list[_HankSlot],
) -> _HankLineage | None:
  # Slice paths store normalized range bounds, not raw Python slice syntax.
  lineage = container._hank_lineage
  if container._hank_original and lineage is not None:
    nested_call_id, source_refs, path = lineage
    return nested_call_id, source_refs, (*path, {"slice": list(key.indices(len(container)))})
  origins = [_hank_slot_origin(value, slot) for value, slot in zip(values, slots)]
  if not origins or origins[0] is None:
    return None
  nested_call_id, source_refs, path = origins[0]
  if not path or not isinstance(path[-1], int):
    return None
  indices = []
  for origin in origins:
    if origin is None:
      return None
    call_id, refs, child_path = origin
    if call_id != nested_call_id or refs != source_refs or child_path[:-1] != path[:-1]:
      return None
    if not child_path or not isinstance(child_path[-1], int):
      return None
    indices.append(child_path[-1])
  step = indices[1] - indices[0] if len(indices) > 1 else 1
  if not step or any(index != indices[0] + position * step for position, index in enumerate(indices)):
    return None
  stop = indices[-1] + (1 if step > 0 else -1)
  return nested_call_id, source_refs, (*path[:-1], {"slice": [indices[0], stop, step]})


def _hank_reference(value, lineage):
  if lineage is None:
    return {"nested_call_id": None, "source_refs": [], "path": [], "value": _hank_plain(value)}
  nested_call_id, source_refs, path = lineage
  return {
    "nested_call_id": nested_call_id, "source_refs": list(source_refs),
    "path": list(path), "value": _hank_plain(value),
  }


def _hank_carry(value, nested_call_id, source_refs, path=()) -> _HankAny:
  """Materialize each container once, retaining references rather than snapshots."""
  if isinstance(value, dict):
    carrier = _HankRefDict()
    carrier._hank_lineage = (nested_call_id, source_refs, path)
    carrier._hank_original = True
    for key, child in value.items():
      child_path = (*path, key)
      child = _hank_carry(child, nested_call_id, source_refs, child_path)
      dict.__setitem__(carrier, key, child)
      origin: _HankLineage = (nested_call_id, source_refs, child_path)
      carrier._hank_slots[key] = (child, origin)
    return carrier
  if isinstance(value, list):
    carrier = _HankRefList()
    carrier._hank_lineage = (nested_call_id, source_refs, path)
    carrier._hank_original = True
    for index, child in enumerate(value):
      child_path = (*path, index)
      child = _hank_carry(child, nested_call_id, source_refs, child_path)
      list.append(carrier, child)
      origin = (nested_call_id, source_refs, child_path)
      carrier._hank_slots.append((child, origin))
    return carrier
  return _hank_scalar(value, (nested_call_id, source_refs, path))


def _hank_plain(value):
  """Expose a numpy/pandas scalar's native JSON value without copying a tree."""
  item = getattr(value, "item", None)
  if callable(item) and not isinstance(value, (dict, list, tuple, str, bytes)):
    try:
      return item()
    except (TypeError, ValueError):
      return value
  return value




def _hank_parse_source_index(raw: object) -> int | None:
  if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
    return int(raw)
  if isinstance(raw, str):
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
      text = text[1:-1].strip()
    if text.upper().startswith("S") and text[1:].isdigit():
      idx = int(text[1:])
      return idx if idx >= 1 else None
    if text.isdigit():
      idx = int(text)
      return idx if idx >= 1 else None
  return None


def _hank_format_field_path(path: object) -> str | None:
  if not isinstance(path, (list, tuple)) or not path:
    return None
  parts: list[str] = []
  for seg in path:
    if isinstance(seg, (str, int)) and not isinstance(seg, bool):
      parts.append(str(seg))
  return ".".join(parts) if parts else None


def _hank_refs_from_lineage_tuple(nested_call_id: object, source_refs: object, path: object) -> list[dict[str, _HankAny]]:
  refs: list[dict[str, _HankAny]] = []
  if not isinstance(source_refs, (list, tuple)):
    return refs
  field_path = _hank_format_field_path(path)
  call_id = nested_call_id if isinstance(nested_call_id, str) and nested_call_id.strip() else None
  seen: set[tuple[int, str | None, str | None]] = set()
  for raw_ref in source_refs:
    idx = _hank_parse_source_index(raw_ref)
    if idx is None:
      continue
    key = (idx, call_id, field_path)
    if key in seen:
      continue
    seen.add(key)
    entry: dict[str, _HankAny] = {"source_index": idx}
    if call_id is not None:
      entry["tool_call_id"] = call_id
    if field_path is not None:
      entry["field_path"] = field_path
    refs.append(entry)
  return refs


def _hank_walk_trail_refs(node: tuple, out: list[dict[str, _HankAny]]) -> None:
  tag = node[0] if node else None
  if tag == "in" and len(node) >= 4:
    out.extend(_hank_refs_from_lineage_tuple(node[1], node[2], node[3]))
  elif tag == "op" and len(node) >= 3:
    for operand in node[2]:
      if isinstance(operand, tuple):
        _hank_walk_trail_refs(operand, out)
  elif tag == "many" and len(node) >= 4:
    for row_ref in node[3]:
      idx = _hank_parse_source_index(row_ref)
      if idx is not None:
        out.append({"source_index": idx})


def _hank_dedupe_evidence_refs(refs: list[dict[str, _HankAny]]) -> list[dict[str, _HankAny]]:
  seen: set[tuple[int, str | None, str | None, str | None]] = set()
  unique: list[dict[str, _HankAny]] = []
  for ref in refs:
    key = (
      int(ref["source_index"]),
      ref.get("tool_call_id"),
      ref.get("excerpt_id"),
      ref.get("field_path"),
    )
    if key in seen:
      continue
    seen.add(key)
    unique.append(ref)
  return unique


def _hank_is_derive_result(value: object) -> bool:
  return (
    isinstance(value, _HankMapping)
    and value.get("status") == "derived"
    and "value" in value
    and isinstance(value.get("inputs"), (list, tuple))
  )


def _hank_refs_from_derive_result(value: _HankMapping) -> list[dict[str, _HankAny]]:
  refs: list[dict[str, _HankAny]] = []
  top_idx = _hank_parse_source_index(value.get("source_index") or value.get("source_ref"))
  if top_idx is not None:
    refs.append({"source_index": top_idx})
  raw_inputs = value.get("inputs") or ()
  for item in raw_inputs:
    if not isinstance(item, _HankMapping):
      continue
    nested_call_id = item.get("nested_call_id")
    path = item.get("path")
    sources = item.get("sources") or item.get("source_refs") or ()
    refs.extend(_hank_refs_from_lineage_tuple(nested_call_id, sources, path))
  return _hank_dedupe_evidence_refs(refs)


def _hank_evidence_refs_from_value(value: object) -> tuple[list[dict[str, _HankAny]], list[dict[str, _HankAny]]]:
  if isinstance(value, _HankInput):
    return _hank_refs_from_lineage_tuple(
      value.get("nested_call_id"), value.get("source_refs"), value.get("path"),
    ), []
  if isinstance(value, _HankMapping) and _hank_is_derive_result(value):
    return [], _hank_refs_from_derive_result(value)
  trail = _hank_trail(value)
  if trail is not None:
    if trail[0] == "in":
      return _hank_dedupe_evidence_refs(_hank_refs_from_lineage_tuple(trail[1], trail[2], trail[3])), []
    derived: list[dict[str, _HankAny]] = []
    _hank_walk_trail_refs(trail, derived)
    return [], _hank_dedupe_evidence_refs(derived)
  lineage = _hank_origin(value)
  if lineage is not None:
    return _hank_dedupe_evidence_refs(_hank_refs_from_lineage_tuple(lineage[0], lineage[1], lineage[2])), []
  return [], []


def _hank_normalize_evidence_refs(items: object) -> list[dict[str, _HankAny]]:
  if items is None:
    return []
  refs: list[dict[str, _HankAny]] = []
  seq = items if isinstance(items, (list, tuple)) else [items]
  for item in seq:
    if isinstance(item, _HankInput) or _hank_is_derive_result(item) or _hank_trail(item) is not None or _hank_origin(item) is not None:
      direct, derived = _hank_evidence_refs_from_value(item)
      refs.extend(direct)
      refs.extend(derived)
      continue
    if isinstance(item, _HankMapping):
      idx = _hank_parse_source_index(item.get("source_index"))
      if idx is not None:
        entry: dict[str, _HankAny] = {"source_index": idx}
        for opt in ("tool_call_id", "excerpt_id", "field_path"):
          val = item.get(opt)
          if isinstance(val, str) and val.strip():
            entry[opt] = val
        refs.append(entry)
      continue
    idx = _hank_parse_source_index(item)
    if idx is not None:
      refs.append({"source_index": idx})
  return _hank_dedupe_evidence_refs(refs)


def _hank_call_target(operation, args, arguments):
  """Resolve `call`'s three spellings to (operation name, args, input arguments)."""
  if isinstance(operation, str):
    if not operation:
      raise TypeError("hank.call needs a non-empty operation name")
    return operation, args, arguments
  if operation is None and not args:
    next_call = arguments
  elif isinstance(operation, _HankMapping) and not args and not arguments:
    next_call = operation
  else:
    raise TypeError("hank.call takes an operation name, or a next_call mapping alone")
  if "tool_name" not in next_call:
    raise TypeError("hank.call next_call needs 'tool_name' naming the operation")
  name = next_call["tool_name"]
  if not isinstance(name, str) or not name:
    raise TypeError("hank.call next_call 'tool_name' must be a non-empty operation name")
  inner = next_call.get("arguments")
  if inner is None:
    inner = {}
  if not isinstance(inner, _HankMapping) or not all(isinstance(key, str) for key in inner):
    raise TypeError("hank.call next_call 'arguments' must be an object")
  return name, (), dict(inner)


class HankBridge:
  """Calls the current cell's granted, code-callable operations.

  `call`/`search`/`describe` invoke host operations. `input` selects retained
  producer operands and `derive` publishes their expression and issued sources.
  Other public attributes forward to granted code-callable operations or
  delegation operations such as `agent`, `wait`, `completion`, and `judge`.
  Dict/list results behave as Python containers while keeping their original
  reference across cells; their numbers remember it through arithmetic, and
  the kernel declares each computed figure a cell wrote (`_declare_figures`).
  `_bind_cell` changes only the transport and token.
  """

  def __init__(self, transport: _HankTransport | None = None, token=None):
    self._transport = transport
    self._token = token
    self._parent_call_id = None
    self._seq = 0
    self._nonce = _hank_secrets.token_hex(12)
    self._lock = _hank_threading.RLock()

  def _bind_cell(self, transport: _HankTransport | None = None, token=None, parent_call_id=None):
    with self._lock:
      self._transport = transport
      self._token = token
      self._parent_call_id = parent_call_id
    return self

  def __getattr__(self, name):
    if name.startswith("_") or name == "code_execute":
      raise AttributeError(name)

    def operation(*args, **kwargs):
      return self.call(name, *args, **kwargs)

    operation.__name__ = name
    return operation

  def call(self, operation=None, /, *args, **arguments):
    """Run one code-callable operation; returns its plain result payload.

    `hank.call("name", *args, **kwargs)`; or a `next_call` mapping
    (`{"tool_name": name, "arguments": {...}}`), passed positionally or
    unpacked as `hank.call(**next_call)`. A positional or keyword `operation=`
    after the name is an ordinary argument of the called operation.
    """
    raw_next_call = (
      arguments
      if operation is None and not args
      else operation
      if isinstance(operation, _HankMapping) and not args and not arguments
      else None
    )
    operation, args, arguments = _hank_call_target(operation, args, arguments)
    frame: dict[str, _HankAny] = {"type": "tool_call", "operation": operation, "input": arguments}
    if raw_next_call is not None:
      frame["next_call"] = dict(raw_next_call)
    if args:
      frame["args"] = list(args)
    return self._request(frame)

  async def acall(self, operation=None, /, *args, **arguments):
    """`call` from async code: the blocking exchange runs on a worker thread.

    The cell's clock is paused for the wait (`_HANK_PAUSES_CELL` is True in the
    worker's context, which `asyncio.to_thread` copies from this task).
    """
    token = _HANK_PAUSES_CELL.set(True)
    try:
      return await _hank_asyncio.to_thread(self.call, operation, *args, **arguments)
    finally:
      _HANK_PAUSES_CELL.reset(token)

  def search(self, query, /):
    """Code-callable operations whose name or description mentions query."""
    return self._request({"type": "catalog", "request": "search", "query": query})

  def describe(self, operation, /):
    """Name, description and input schema of one code-callable operation."""
    return self._request({"type": "catalog", "request": "describe", "operation": operation})

  def source(self, index, /):
    """Return the session's [S<index>] payload or computed figure carrying its row reference."""
    if isinstance(index, bool) or not isinstance(index, int):
      raise TypeError("hank.source needs a positive integer row index")
    if index < 1:
      raise ValueError("hank.source needs a positive integer row index")
    payload = self._request({"type": "source", "index": index})
    if isinstance(payload, dict) and payload.get("kind") == "computed":
      raw_inputs = payload["inputs"]
      expr_inputs = tuple(
        (
          str(item["name"]),
          item.get("nested_call_id"),
          tuple(item["source_refs"]),
          None if item.get("path") is None else tuple(
            {"slice": list(part["slice"])} if isinstance(part, dict) else part
            for part in item["path"]
          ),
          item.get("value"),
        )
        for item in raw_inputs
      )
      template = str(payload["expression"])
      expr_typed = tuple(payload.get("typed") or ())
      trail = ("expr", template, expr_inputs, expr_typed, _hank_expr_precedence(template))
      return _hank_number(payload["value"], trail)
    if isinstance(payload, dict) and payload.get("kind") == "scalar":
      return _hank_scalar(
        payload["value"],
        (payload["nested_call_id"], tuple(payload["source_refs"]), ()),
      )
    if isinstance(payload, dict) and payload.get("kind") == "result":
      return self.carry(payload["result"], payload["nested_call_id"], payload["source_refs"])
    return payload

  def result(self, tool_call_id, /):
    """Return a retained direct tool call result from this session by its tool_call_id."""
    if not isinstance(tool_call_id, str) or not tool_call_id.strip():
      raise ValueError("hank.result needs a non-empty string tool_call_id")
    payload = self._request({"type": "direct_result", "tool_call_id": tool_call_id.strip()})
    if isinstance(payload, dict) and payload.get("kind") == "result":
      return self.carry(payload["result"], payload["nested_call_id"], payload["source_refs"])
    return payload

  def results(self, *, tool=None):
    """List retained direct tool call results in this session (optionally filtered by tool name)."""
    if tool is not None and (not isinstance(tool, str) or not tool.strip()):
      raise ValueError("hank.results tool filter must be a non-empty string or None")
    return self._request({
      "type": "direct_results",
      "tool": tool.strip() if isinstance(tool, str) else None,
    })

  @staticmethod
  def carry(result, nested_call_id, source_refs) -> _HankAny:
    """Attach the parent-issued reference to a bridge or native producer result."""
    return _hank_carry(result, nested_call_id, tuple(source_refs))

  def input(self, container, key):
    """Select the current value together with its own original operand reference."""
    value = container[key]
    if isinstance(container, _HankRefList):
      lineage = (
        _hank_origin(value) if isinstance(key, slice)
        else _hank_slot_origin(value, container._hank_slots[_hank_index(key)])
      )
    elif isinstance(container, _HankRefDict):
      lineage = _hank_slot_origin(value, container._hank_slots.get(key))
    else:
      lineage = _hank_origin(value)
    return _HankInput(**_hank_reference(value, lineage))

  def derive(self, name, value, *, expression, inputs):
    """Publish a derived row; literal operands publish an input_unsourced finding."""
    references = []
    for item in inputs:
      if isinstance(item, _HankInput):
        operand = item["value"]
        changed = operand is not item._hank_operand or (
          isinstance(operand, (_HankRefDict, _HankRefList)) and _hank_origin(operand) is None
        )
        references.append(_hank_reference(operand, None) if changed else dict(item))
      else:
        references.append(_hank_reference(item, _hank_origin(item)))
    return self._request({
      "type": "derive", "name": name, "value": _hank_plain(value),
      "expression": expression, "inputs": references,
    })

  def evidence_cell(
    self,
    value,
    *,
    value_kind=None,
    unit=None,
    scale=None,
    decimals=None,
    as_of=None,
    source_refs=None,
    derived_from=None,
    note=None,
  ):
    """Build a `hank_evidence_blocks.v1` cell carrying automatic `_hank_trail` lineage.

    Direct tool-result scalars populate `source_refs` (with `tool_call_id` and
    `field_path`); arithmetic expressions over tool-result scalars populate
    `derived_from` automatically with zero manual `[S#]` retyping.
    """
    auto_direct, auto_derived = _hank_evidence_refs_from_value(value)
    resolved_direct = (
      _hank_normalize_evidence_refs(source_refs) if source_refs is not None else auto_direct
    )
    resolved_derived = (
      _hank_normalize_evidence_refs(derived_from) if derived_from is not None else auto_derived
    )
    raw = (
      value["value"]
      if isinstance(value, _HankInput) or _hank_is_derive_result(value)
      else value
    )
    plain = _hank_builtin(_hank_plain(raw))
    cell = {
      "value": plain,
      "source_refs": resolved_direct,
    }
    if resolved_derived:
      cell["derived_from"] = resolved_derived
    if value_kind is not None:
      cell["value_kind"] = value_kind
    if unit is not None:
      cell["unit"] = unit
    if scale is not None:
      cell["scale"] = scale
    if decimals is not None:
      cell["decimals"] = decimals
    if as_of is not None:
      cell["as_of"] = as_of
    if note is not None:
      cell["note"] = note
    return cell

  def evidence_envelope(self, blocks, *, lead_text=None, tail_text=None):
    """Wrap typed `evidence-table` / `kpi-strip` blocks into a `hank_evidence_blocks.v1` envelope."""
    envelope = {
      "kind": "hank_evidence_blocks.v1",
      "contract_version": 1,
      "blocks": list(blocks),
    }
    if lead_text is not None:
      envelope["lead_text"] = lead_text
    if tail_text is not None:
      envelope["tail_text"] = tail_text
    return envelope

  def _declare_figures(self):
    """Send the figures the ending cell wrote, in one frame; never raises.

    Called by the kernel once a cell has run without error. A lost or refused
    declaration leaves the cell's figures undeclared, never the cell failed.
    """
    figures, more = _HANK_FIGURES.end()
    if not figures:
      return
    try:
      self._request({"type": "figures", "figures": figures, "more": more})
    except (HankBridgeError, TypeError):
      pass

  def _request(self, frame):
    # The lock covers only the binding snapshot and the sequence number; the
    # exchange itself runs unlocked so concurrent calls overlap on the wire.
    with self._lock:
      transport = self._transport
      token = self._token
      parent_call_id = self._parent_call_id or _hank_os.environ.get("AGENT_TELEMETRY_TOOL_CALL_ID")
      self._seq += 1
      call_id = f"{self._nonce}.{self._seq}"
    if transport is None:
      raise HankBridgeError("bridge_unavailable", "hank is only available inside a bridged code_execute cell")
    reply = self._exchange(transport, {**frame, "parent_call_id": parent_call_id, "call_id": call_id, "cell_token": token})
    result = reply.get("result")
    source_refs = reply.get("source_refs")
    return result if source_refs is None else self.carry(result, reply["nested_call_id"], source_refs)

  def _exchange(self, transport: _HankTransport, payload):
    call_id = payload["call_id"]
    try:
      reply = transport.exchange(payload)
    except _hank_codec.ProtocolError as exc:
      raise HankBridgeError("protocol_error", str(exc)) from None
    except OSError as exc:
      raise HankBridgeError("bridge_closed", str(exc)) from None
    if not isinstance(reply, dict):
      raise HankBridgeError("protocol_error", "reply is not an object")
    error = reply.get("error") or {}
    if not isinstance(error, dict):
      raise HankBridgeError("protocol_error", "reply error is not an object")
    if reply.get("call_id") != call_id and not (
      reply.get("call_id") is None and error.get("code") == "protocol_error"
    ):
      raise HankBridgeError("protocol_error", f"reply for {reply.get('call_id')!r}, expected {call_id!r}")
    next_call = error.get("next_call")
    if next_call is not None:
      if not isinstance(next_call, _HankMapping):
        raise HankBridgeError("protocol_error", "malformed next_call: expected a mapping or None")
      try:
        _hank_call_target(next_call, (), {})
      except TypeError as exc:
        raise HankBridgeError("protocol_error", f"malformed next_call: {exc}") from None
    if not reply.get("ok"):
      if error.get("code") == "type_error":
        raise TypeError(str(error.get("message") or ""))
      raise HankBridgeError(
        str(error.get("code") or "bridge_error"),
        str(error.get("message") or ""),
        next_call,
      )
    return reply
