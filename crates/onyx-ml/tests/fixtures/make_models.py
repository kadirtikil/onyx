#!/usr/bin/env python3
"""Writes the tiny ONNX models Onyx's tests use (taken from Laravel Orca, same author). Standard library only: it
encodes the ONNX protobuf by hand, so no `onnx` package is needed. Run it from this directory; the outputs are
committed.

- sentiment.onnx: text classifier. input_ids, attention_mask (int64 [N, S]) -> last_hidden_state [N, S, 4] and
  logits [N, 3] (negative, neutral, positive), from a mean-pooled 4-dim word embedding. Pairs with tokenizer.json.
- tabular.onnx: features (float [N, 4]) -> logits [N, 3] = features x W + b.
- masked.onnx: x (float [N, 3]) and mask (bool [N, 3]) -> scores (float [N, 3]) = x where mask is true, else 0;
  inverted (bool [N, 3]) = not mask; wide (double [N, 3]) = x as double, a type Onyx can't read, for testing that
  unselected outputs are skipped.
"""

import json
import struct

FLOAT, INT64, BOOL, DOUBLE = 1, 7, 9, 11


def varint(n):
    out = bytearray()
    n &= (1 << 64) - 1
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def field(number, wire, payload):
    return varint(number << 3 | wire) + payload


def num(number, value):
    return field(number, 0, varint(value))


def blob(number, data):
    if isinstance(data, str):
        data = data.encode()
    return field(number, 2, varint(len(data)) + data)


def tensor(name, dims, dtype, values):
    raw = struct.pack("<%d%s" % (len(values), "f" if dtype == FLOAT else "q"), *values)
    return b"".join(num(1, d) for d in dims) + num(2, dtype) + blob(8, name) + blob(9, raw)


def value_info(name, dtype, dims):
    shape = b"".join(blob(1, blob(2, d) if isinstance(d, str) else num(1, d)) for d in dims)
    return blob(1, name) + blob(2, blob(1, num(1, dtype) + blob(2, shape)))


def attribute_int(name, value):
    return blob(1, name) + num(3, value) + num(20, 2)  # type INT


def node(op, inputs, outputs, *attributes):
    return (
        b"".join(blob(1, i) for i in inputs)
        + b"".join(blob(2, o) for o in outputs)
        + blob(3, outputs[0])
        + blob(4, op)
        + b"".join(blob(5, a) for a in attributes)
    )


def model(graph_name, nodes, initializers, inputs, outputs):
    graph = (
        b"".join(blob(1, n) for n in nodes)
        + blob(2, graph_name)
        + b"".join(blob(5, t) for t in initializers)
        + b"".join(blob(11, v) for v in inputs)
        + b"".join(blob(12, v) for v in outputs)
    )
    opset = blob(1, "") + num(2, 13)
    return num(1, 8) + blob(2, "onyx-fixtures") + blob(7, graph) + blob(8, opset)


VOCAB = ["[PAD]", "[UNK]", "good", "great", "bad", "awful", "okay", "fine"]
# Dimensions: negative, neutral, positive, unused.
EMBEDDING = [
    [0, 0, 0, 0],
    [0, 0.3, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 2, 0],
    [1, 0, 0, 0],
    [2, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 1, 0, 0],
]
W = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]


def flat(rows):
    return [float(v) for row in rows for v in row]


def sentiment():
    nodes = [
        node("Gather", ["embedding", "input_ids"], ["last_hidden_state"], attribute_int("axis", 0)),
        node("Cast", ["attention_mask"], ["mask"], attribute_int("to", FLOAT)),
        node("Unsqueeze", ["mask", "axis_2"], ["mask3"]),
        node("Mul", ["last_hidden_state", "mask3"], ["masked"]),
        node("ReduceSum", ["masked", "axis_1"], ["summed"], attribute_int("keepdims", 0)),
        node("ReduceSum", ["mask", "axis_1"], ["count"], attribute_int("keepdims", 1)),
        node("Div", ["summed", "count"], ["pooled"]),
        node("MatMul", ["pooled", "weight"], ["scores"]),
        node("Add", ["scores", "bias"], ["logits"]),
    ]
    initializers = [
        tensor("embedding", [len(VOCAB), 4], FLOAT, flat(EMBEDDING)),
        tensor("weight", [4, 3], FLOAT, flat(W)),
        tensor("bias", [3], FLOAT, [0.0, 0.0, 0.0]),
        tensor("axis_1", [1], INT64, [1]),
        tensor("axis_2", [1], INT64, [2]),
    ]
    inputs = [value_info("input_ids", INT64, ["batch", "sequence"]), value_info("attention_mask", INT64, ["batch", "sequence"])]
    outputs = [value_info("last_hidden_state", FLOAT, ["batch", "sequence", 4]), value_info("logits", FLOAT, ["batch", 3])]
    return model("sentiment", nodes, initializers, inputs, outputs)


def tabular():
    nodes = [node("MatMul", ["features", "weight"], ["scores"]), node("Add", ["scores", "bias"], ["logits"])]
    initializers = [tensor("weight", [4, 3], FLOAT, flat(W)), tensor("bias", [3], FLOAT, [0.0, 0.0, 0.5])]
    return model("tabular", nodes, initializers, [value_info("features", FLOAT, ["batch", 4])], [value_info("logits", FLOAT, ["batch", 3])])


def masked():
    nodes = [
        node("Cast", ["mask"], ["mask_float"], attribute_int("to", FLOAT)),
        node("Mul", ["x", "mask_float"], ["scores"]),
        node("Not", ["mask"], ["inverted"]),
        node("Cast", ["x"], ["wide"], attribute_int("to", DOUBLE)),
    ]
    inputs = [value_info("x", FLOAT, ["batch", 3]), value_info("mask", BOOL, ["batch", 3])]
    outputs = [
        value_info("scores", FLOAT, ["batch", 3]),
        value_info("inverted", BOOL, ["batch", 3]),
        value_info("wide", DOUBLE, ["batch", 3]),
    ]
    return model("masked", nodes, [], inputs, outputs)


TOKENIZER = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {"id": 0, "content": "[PAD]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 1, "content": "[UNK]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
    ],
    "normalizer": {"type": "Lowercase"},
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": None,
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": {word: i for i, word in enumerate(VOCAB)}, "unk_token": "[UNK]"},
}

if __name__ == "__main__":
    with open("sentiment.onnx", "wb") as f:
        f.write(sentiment())
    with open("tabular.onnx", "wb") as f:
        f.write(tabular())
    with open("masked.onnx", "wb") as f:
        f.write(masked())
    with open("tokenizer.json", "w") as f:
        json.dump(TOKENIZER, f, indent=2)
        f.write("\n")
