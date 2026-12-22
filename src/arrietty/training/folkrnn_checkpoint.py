"""Non-executing, SHA-pinned decoder of the official folk-rnn v2 checkpoint."""

from __future__ import annotations

import hashlib
import pickletools
from pathlib import Path

import numpy as np

SHA256 = "dd0836e089cc7e8abae521f5b041da91992226ccc968d4f57efa072db3607901"
FILE_SIZE = 24_282_377
_GLOBALS = {"numpy.core.multiarray _reconstruct", "numpy ndarray", "numpy dtype", "numpy.core.multiarray scalar"}


class _Array:
    value = None


class _DType:
    def __init__(self, value):
        self.value = value


def _bytes(value):
    if not isinstance(value, str):
        raise ValueError("Expected protocol-2 byte string")
    return value.encode("latin1")


def _reduce(target, args):
    if not isinstance(args, tuple):
        raise ValueError("Invalid REDUCE arguments")
    if target == "numpy dtype" and len(args) == 3 and args[0] in ("f4", "f8") and args[1:] == (0, 1):
        return _DType(np.dtype(args[0]))
    if target == "numpy.core.multiarray _reconstruct" and len(args) == 3 and args[0] == "numpy ndarray" and args[1] == (0,):
        return _Array()
    if target == "numpy.core.multiarray scalar" and len(args) == 2 and isinstance(args[0], _DType):
        dtype = args[0].value
        raw = _bytes(args[1])
        if len(raw) != dtype.itemsize:
            raise ValueError("Invalid scalar payload")
        return np.frombuffer(raw, dtype=dtype)[0].item()
    raise ValueError("Unsupported REDUCE")


def _build(target, state):
    if isinstance(target, _DType) and isinstance(state, tuple) and len(state) == 8:
        if state not in ((3, "<", None, None, None, -1, -1, 0), (3, ">", None, None, None, -1, -1, 0)):
            raise ValueError("Unsupported dtype state")
        target.value = np.dtype(state[1] + target.value.str[-2:])
        return target
    if isinstance(target, _Array) and isinstance(state, tuple) and len(state) == 5:
        version, shape, dtype, fortran, payload = state
        if version != 1 or not isinstance(shape, tuple) or not isinstance(dtype, _DType) or type(fortran) is not bool:
            raise ValueError("Invalid ndarray state")
        if len(shape) > 3 or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError("Invalid ndarray shape")
        count = 1
        for n in shape:
            count *= n
            if count > 5_000_000:
                raise ValueError("Oversized ndarray")
        raw = _bytes(payload)
        if dtype.value.kind != "f" or len(raw) != count * dtype.value.itemsize:
            raise ValueError("Invalid ndarray payload")
        target.value = np.frombuffer(raw, dtype=dtype.value).reshape(shape, order="F" if fortran else "C").copy()
        return target
    raise ValueError("Unsupported BUILD")


def _decode(data):
    stack, memo = [], {}
    mark = object()
    started = False
    for op, arg, pos in pickletools.genops(data):
        name = op.name
        if name == "PROTO":
            if started or pos != 0 or arg != 2:
                raise ValueError("Expected protocol 2")
            started = True
        elif not started:
            raise ValueError("Missing pickle protocol")
        elif name in ("EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "NONE", "NEWFALSE"):
            stack.append({"EMPTY_DICT": dict, "EMPTY_LIST": list, "EMPTY_TUPLE": tuple,
                          "NONE": lambda: None, "NEWFALSE": lambda: False}[name]())
        elif name == "MARK":
            stack.append(mark)
        elif name in ("SHORT_BINSTRING", "BINSTRING", "BININT", "BININT1", "BININT2"):
            stack.append(arg)
        elif name == "GLOBAL":
            if arg not in _GLOBALS:
                raise ValueError("Forbidden GLOBAL")
            stack.append(arg)
        elif name in ("BINPUT", "LONG_BINPUT"):
            if not stack or arg in memo or not 0 <= arg < 200_000:
                raise ValueError("Invalid memo write")
            memo[arg] = stack[-1]
        elif name in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(name[-1])
            values = tuple(stack[-n:])
            del stack[-n:]
            stack.append(values)
        elif name in ("TUPLE", "APPENDS", "SETITEMS"):
            try:
                index = len(stack) - 1 - stack[::-1].index(mark)
            except ValueError as exc:
                raise ValueError("Missing MARK") from exc
            values = stack[index + 1:]
            del stack[index:]
            if name == "TUPLE":
                stack.append(tuple(values))
            elif name == "APPENDS":
                target = stack[-1]
                if not isinstance(target, list) or len(target) + len(values) > 1_000_000:
                    raise ValueError("Invalid list")
                target.extend(values)
            else:
                target = stack[-1]
                if not isinstance(target, dict) or len(values) % 2 or len(target) + len(values) // 2 > 1_000_000:
                    raise ValueError("Invalid dictionary")
                target.update(zip(values[::2], values[1::2]))
        elif name in ("REDUCE", "BUILD"):
            if len(stack) < 2:
                raise ValueError("Invalid stack")
            argument, target = stack.pop(), stack.pop()
            stack.append(_reduce(target, argument) if name == "REDUCE" else _build(target, argument))
        elif name == "STOP":
            if len(stack) != 1 or pos != len(data) - 1:
                raise ValueError("Invalid termination")
            return stack[0]
        else:
            raise ValueError("Forbidden opcode: " + name)
        if len(stack) > 1_000_000:
            raise ValueError("Oversized stack")
    raise ValueError("Unterminated pickle")


def load_folkrnn_checkpoint(path: str | Path) -> dict:
    """Read the exact official v2 blob without invoking pickle execution."""
    path = Path(path)
    if path.stat().st_size != FILE_SIZE:
        raise ValueError("Unexpected checkpoint size")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Checkpoint SHA-256 mismatch")
    result = _decode(data)
    if not isinstance(result, dict) or set(result) != {
        "token2idx", "losses_train", "epoch_since_start", "experiment_id",
        "losses_eval_valid", "learning_rate", "configuration", "param_values",
        "iters_since_start",
    }:
        raise ValueError("Invalid checkpoint root")
    def unwrap(value):
        if isinstance(value, _Array):
            if value.value is None:
                raise ValueError("Incomplete ndarray")
            return value.value
        if isinstance(value, _DType):
            raise ValueError("Unexpected dtype")
        if isinstance(value, list):
            return [unwrap(item) for item in value]
        if isinstance(value, dict):
            return {key: unwrap(item) for key, item in value.items()}
        return value
    result = unwrap(result)
    vocabulary = result["token2idx"]
    if (not isinstance(vocabulary, dict) or len(vocabulary) != 137
            or any(not isinstance(token, str) for token in vocabulary)
            or set(vocabulary.values()) != set(range(137))):
        raise ValueError("Invalid token vocabulary")
    params = result["param_values"]
    # The first layer consumes 137 embeddings; subsequent layers consume 512 features.
    expected = [(137, 137)]
    for layer in range(3):
        size = 137 if layer == 0 else 512
        expected.extend(shape for _ in range(4) for shape in ((size, 512), (512, 512), (512,)))
        expected.extend([(1, 512), (1, 512)])
    expected.extend([(512, 137), (137,)])
    if (not isinstance(params, list) or len(params) != 45
            or any(not isinstance(array, np.ndarray) or array.dtype != np.dtype("float32")
                   or array.shape != shape for array, shape in zip(params, expected))):
        raise ValueError("Invalid model parameters")
    result["sha256"] = SHA256
    return result
