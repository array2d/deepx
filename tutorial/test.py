import argparse
from contextlib import contextmanager
import ctypes
from dataclasses import replace
import errno
from itertools import product
import json
from math import isclose, prod
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

tutorial = Path(__file__).resolve().parent
project = tutorial.parent
sys.path.insert(0, str(project / "rwkernel/tool"))
import tilelang_forward as inference
from tutorial.cuda import test

kvlang = inference.project
tools = kvlang / "bin"
model = "deepx/model/mlp"
fields = ("hidden_weight", "hidden_bias", "output_weight", "output_bias")


def run(store, function, reads=(), writes=()):
    command = [tools / "kvlang", "call", store, "/lib/" + function]
    command.extend("--read=/test/" + key for key in reads)
    command.extend("--write=_" if key == "_" else "--write=/test/" + key for key in writes)
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{function}\n{result.stderr}")
    return [[float(value) for value in line.split()] for line in result.stdout.splitlines()]


def prepare(store):
    command = tools / "kvlanglayout"
    tensor = project / "lib/safetensors/_tensor.c"
    with tempfile.TemporaryDirectory() as directory:
        invalid = Path(directory) / tensor.name
        invalid.write_bytes(tensor.read_bytes().replace(b"\n", b" on gpu/nvidia\n", 1))
        rejected = subprocess.run([tools / "rwkernellayout", store, "clang", invalid], capture_output=True)
        assert rejected.returncode and b"_tensor.c:1:" in rejected.stderr and b"unsupported c" in rejected.stderr, rejected
    kernels = ("_assert", "_copy", "stdio/_write", "stdio/_writeerror", "ndarray/_at", "ndarray/_set", "ndarray/_fill",
               "ndarray/_copy", "ndarray/_numel", "ndarray/_shape", "ndarray/_reinterpret", "ndarray/_reshape",
               "cuda/_h2d", "networld/fs/_read", "string/_encode", "string/_cmp", "struct/_new")
    subprocess.run([tools / "rwkernellayout", store, "clang", *(kvlang / "rwkernel" / (name + ".c") for name in kernels),
                    tensor, project / "lib/gguf/_tensor.c", project / "lib/quantization/_q8_0.c"], check=True)
    for source in ("stdlib/stdio/print.kv", "stdlib/print.kv"):
        subprocess.run([command, kvlang / source, store], check=True, stdout=subprocess.DEVNULL)
    with connection(store) as handle:
        check_operator_parameters(handle, "gguf/_tensor", ["[]char/utf8|[]char/utf32"], ["map", "map"])
        check_operator_parameters(handle, "quantization/_q8_0", ["[+]float32|[+]uint16"], ["[+]uint8"])
        check_operator_parameters(handle, "safetensors/_tensor", ["[]char/utf8|[]char/utf32"], ["map"])
        definition = test.Definition(handle, "safetensors/_tensor")
        assert definition.read(b".implementation/cpu/c/target") == b"host"
        assert definition.read(b".src/cpu/c/tensor.c") == tensor.read_bytes()
    for source in ("lib/linear", "lib/model/mlp/loader", "lib/model/mlp/forward", "tutorial/mlp", "tutorial/01-forward"):
        subprocess.run([command, project / (source + ".kv"), store], check=True, stdout=subprocess.DEVNULL)
    prepare_training(store)


def prepare_differentiation(store):
    command = tools / "kvlanglayout"
    kernels = ("string/_len", "string/_formatint", "string/_find", "string/_concat", "string/_slice", "map/_new",
               "kvspace/_listlen", "kvspace/_listat", "kvlang/_resolvekey", "kvlang/_function", "kvlang/_layout")
    subprocess.run([tools / "rwkernellayout", store, "clang", *(kvlang / "rwkernel" / (name + ".c") for name in kernels)],
                   check=True)
    subprocess.run([command, project / "lib/train/differentiate.kv", store], check=True, stdout=subprocess.DEVNULL)


def prepare_training(store):
    command = tools / "kvlanglayout"
    prepare_differentiation(store)
    for source in ("lib/train/loss", "lib/train/optimizer", "lib/model/mlp/backward", "tutorial/02-backward"):
        subprocess.run([command, project / (source + ".kv"), store], check=True, stdout=subprocess.DEVNULL)
    with connection(store) as handle:
        original = test.Definition(handle, model + "/forward")
        source = original.read(b".src")
        created = original.read("‥ctime".encode())
        names = test.execute(store, "/lib/tutorial/differentiate")
        assert names == ["derivative/" + model + "/forward", "derivative/deepx/train/half_squared_error"], names
        assert source == original.read(b".src") and created == original.read("‥ctime".encode())
        for name in names:
            assert test.Definition(handle, name).read(b".src").startswith(f"def {name}(".encode())
    subprocess.run([command, tutorial / "03-train.kv", store], check=True, stdout=subprocess.DEVNULL)


@contextmanager
def connection(store):
    handle = test.space.kvspaceConnect(store.encode())
    if not handle:
        raise RuntimeError(store)
    try:
        yield handle
    finally:
        test.space.kvspaceClose(handle)


def check_close(actual, expected):
    assert isclose(actual, expected, abs_tol=2e-8, rel_tol=2e-8), (actual, expected)


def load_sample(store, data, shape=(4, 2), element="F64"):
    run(store, "tutorial/sample", writes=("sample/",))
    payload = bytearray()
    metadata = {}
    for field, dimensions in zip(fields, (shape, (4,), (1, 4), (1,))):
        offset = len(payload)
        payload.extend(data.get("sample/weights/" + field))
        metadata[field] = dict(dtype=element, shape=dimensions, data_offsets=[offset, len(payload)])
    header = json.dumps(metadata).encode()
    header += b" " * (-len(header) % 8)
    with tempfile.NamedTemporaryFile() as source:
        source.write(struct.pack("<Q", len(header)) + header + payload)
        source.flush()
        data.put("path", source.name.encode())
        run(store, model + "/locate", ("path",), ("index/",))
        run(store, model + "/load", ("path", "index/"), ("loaded/",))


def check_loader(store, data):
    load_sample(store, data)
    for field in fields:
        assert data.get("loaded/" + field) == data.get("sample/weights/" + field)
    run(store, model + "/forward", ("loaded/", "sample/input"), ("prediction", "activation"))
    assert struct.unpack("<d", data.get("prediction")) == (10.5,)
    for settings in (dict(shape=(2, 4)), dict(shape=(4, 2, 1)), dict(element="I64")):
        try:
            load_sample(store, data, **settings)
        except RuntimeError as error:
            assert model + "/read_tensor" in str(error), error
            if "element" in settings or len(settings["shape"]) > 2:
                assert "[assertion-failed]" in str(error), error
        else:
            raise AssertionError(settings)
    print("PASS Safetensors weights, transposed shape and wrong element type rejected", flush=True)


def compare_pytorch(data, step):
    import torch
    from torch.nn.functional import linear

    generator = torch.Generator().manual_seed(676)
    keys = ("sample/input", "sample/target", "rate") + tuple("sample/weights/" + field for field in fields)
    maximum = 0.0
    for index in range(65):
        features, target, *weights = [
            torch.randn(shape, dtype=torch.float64, generator=generator)
            for shape in ((2,), (), (4, 2), (4,), (1, 4), (1,))
        ]
        if index == 0:
            features.zero_()
            weights[1].zero_()
        rate = torch.rand((), dtype=torch.float64, generator=generator) * 0.05
        for key, tensor in zip(keys, (features, target, rate, *weights)):
            kind = inference.array_type(tensor.shape) if tensor.ndim else "float64"
            data.put(key, tensor.numpy().tobytes(), kind)
        for tensor in (features, *weights):
            tensor.requires_grad_()
        hidden = torch.relu(linear(features, *weights[:2]))
        prediction = linear(hidden, *weights[2:])[0]
        loss = 0.5 * (prediction - target).square()
        input_slope, *slopes = torch.autograd.grad(loss, (features, *weights))
        expected = torch.cat([input_slope, *(slope.flatten() for slope in slopes)])
        updated = torch.cat([(weight.detach() - rate * slope).flatten() for weight, slope in zip(weights, slopes)])
        value, error, gradient, actual = step()
        input_gradient = struct.unpack("<2d", data.get("input_gradient"))
        derivatives = torch.tensor([*input_gradient, *gradient], dtype=torch.float64)
        torch.testing.assert_close(derivatives, expected, atol=1e-12, rtol=1e-12)
        maximum = max(maximum, (derivatives - expected).abs().max().item())
        for observed, reference in ((value, prediction), (error, loss), (actual, updated)):
            result = torch.tensor(observed, dtype=torch.float64)
            torch.testing.assert_close(result, reference.detach(), atol=1e-12, rtol=1e-12)
    print(f"PASS PyTorch CPU, 130 input gradients, 1105 weight gradients and updates, max gradient error {maximum:.3g}", flush=True)


def check_transform(store):
    source = """def install(*[]char/utf32 #source) -> (/lib/, *[]char/utf32 #result) {
    kvlang/_layout(*source) -> (/lib/, *result)
}
def inspect(*[]char/utf32 #name) -> (*map #result) {
    *result/ = kvlang/_function(*name)
}"""
    subprocess.run([tools / "kvlanglayout", "/dev/stdin", store], input=source, text=True, check=True, stdout=subprocess.DEVNULL)
    formulas = """def polynomial(*float64 #x) -> (*float64 #output) {
    *output = *x × *x + *x
}
def overwrite(*float64 #x) -> (*float64 #output) {
    value:float64 = *x
    value = value × value
    *output = value × *x + *x
}
def ratio(*float64 #x, *float64 #y) -> (*float64 #output) {
    *output = (*x - *y) ÷ *y
}
def broadcast(*[2]float64 #input, *float64 #bias) -> (*float64 #output) {
    left:float64 = (*input)[0] + *bias
    right:float64 = (*input)[1] + *bias
    *output = left × right + (*input)[0]
}
def gather(*[3]float64 #input, *int64 #index) -> (*float64 #output) {
    *output = (*input)[*index] × (*input)[*index] + (*input)[0]
}
def matrix(*[2,3]float64 #values) -> (*float64 #output) {
    *output = (*values)[1,2] × (*values)[0,2] - (*values)[1,2]
}
def shared(*[2]float64 #input, *[2,2]float64 #weight, *[2]float64 #bias) -> (*[2]float64 #output) {
    hidden:[]float64 = deepx/linear(*input, *weight, *bias)
    *output = deepx/linear(hidden, *weight, *bias)
}
def reuse(*[2]float64 #input, *[2,2]float64 #weight, *[2]float64 #bias) -> (*[2]float64 #output) {
    hidden:[]float64 = deepx/linear(*input, *weight, *bias)
    next:[]float64 = deepx/linear(hidden, *weight, *bias)
    deepx/relu() -> (hidden)
    *output = deepx/linear(next, *weight, hidden)
}
def nested(*tutorial/Sample/ #sample) -> (*float64 #value) {
    *value = (*sample)/weights/hidden_weight[0,0] × (*sample)/weights/output_bias[0]
}
def lookup(*[]float64 #vector, *[+]float64 #matrix, *int64 #position, *[]float64 #unused) -> (*float64 #value) {
    *value = (*vector)[*position] × (*matrix)[1,*position] + (*vector)[1]
}
def conditional(*float64 #x) -> (*float64 #output) {
    if (*x > 0.0) { *output = *x }
}
def effect(*float64 #x) -> (*float64 #output) {
    println(*x)
    *output = *x
}"""
    with connection(store) as handle:
        test.check(test.space.kvspaceMakeIndex(handle, b"/test/", 6, None, test.text_strict), "/test/")
        data = inference.Definition(handle, test.space, "/test/")

        def transform(function, argument):
            data.put("argument", argument.encode("utf-32le"), "[]char/utf32")
            assert run(store, function, ("argument",), ("result",)) == []
            return data.get("result").decode("utf-32le")

        assert transform("install", formulas) == ""
        assert transform("install", "def polynomial() -> () { missing() }").startswith("error:")
        assert transform("install", "result:float64 = polynomial(1.0)") == "init"
        differentiate = "deepx/train/differentiate"
        functions = ("polynomial", "overwrite", "ratio", "broadcast", "gather", "matrix", "shared", "reuse", "nested", "lookup")
        for name in functions:
            assert transform(differentiate, name) == "derivative/" + name, name
        assert transform(differentiate, "effect") == "error: effect:2:5 .text/[1,0] no derivative for println"
        assert transform(differentiate, "conditional") == "error: conditional .param/[0,1] expected a mandatory W float64 scalar or array"
        for name in ("missing", "kvlang/_layout"):
            assert transform(differentiate, name).startswith("error: expected rwfunc"), name
        data.put("name", (model + "/forward").encode("utf-32le"), "[]char/utf32")
        run(store, "inspect", ("name",), ("program/",))
        for key, expected in (("flags/@[2]int64:0,2", 5), ("reads/@int64:1", 3), ("writes/@int64:1", 1),
                              ("lines/@int64:1", 2), ("columns/@int64:1", 9)):
            assert struct.unpack("<q", data.get("program/" + key)) == (expected,), key
        assert data.get("program/names/@[2]int64:1,0").decode("utf-32le") == "deepx/linear"
        assert data.get("program/types/@[2]int64:1,-2").decode("utf-32le") == "[4,2]float64"
        data.put("name", ("derivative/" + model + "/forward").encode("utf-32le"), "[]char/utf32")
        run(store, "inspect", ("name",), ("program/",))
        rows, = struct.unpack("<q", data.get("program/rows"))
        calls = [data.get(f"program/names/@[2]int64:{row},0").decode("utf-32le") for row in range(1, rows + 1)]
        assert calls.count("deepx/linear_backward") == 2 and "ndarray/_copy" not in calls, calls
        definition = inference.Definition(handle, test.space, "/lib/effect/")
        body = definition.get(".src")
        definition.put(".src", body.replace(b"println(*x)", b"sum:float64 = *x + *x"))
        assert ".src does not match .param or .text" in transform(differentiate, "effect")
        definition.put(".src", body)
    print(f"PASS generated {len(functions)} backward functions before any sample, rejecting effects and inconsistent definitions", flush=True)


def check_derivatives(store, data):
    def put(key, values, shape=()):
        data.put(key, struct.pack(f"<{len(values)}d", *values), inference.array_type(shape) if shape else "float64")

    def verify(name, inputs, reference):
        outputs = tuple(f"{name}_gradient{index}" for index in range(len(reference)))
        run(store, "derivative/" + name, inputs, outputs)
        for key, expected in zip(outputs, reference):
            actual = struct.unpack(f"<{len(expected)}d", data.get(key))
            for value, target in zip(actual, expected):
                check_close(value, target)

    for x, y, seed in ((2.0, 3.0, 1.0), (-1.75, 4.0, -0.5), (0.0, -0.25, 2.0)):
        put("x", [x])
        put("y", [y])
        put("seed", [seed])
        verify("polynomial", ("x", "seed"), [[seed * (2 * x + 1)]])
        verify("overwrite", ("x", "seed"), [[seed * (3 * x * x + 1)]])
        verify("ratio", ("x", "y", "seed"), [[seed / y], [-seed * x / (y * y)]])
    put("seed", [1.0])
    put("pair", [2, 3], (2,))
    put("offset", [1])
    verify("broadcast", ("pair", "offset", "seed"), [[5, 3], [7]])
    put("vector", [1, 2, 3], (3,))
    for index in range(3):
        data.put("index", struct.pack("<q", index), "int64")
        expected = [1.0, 0.0, 0.0]
        expected[index] += 2 * (index + 1)
        verify("gather", ("vector", "index", "seed"), [expected])
    put("matrix", range(1, 7), (2, 3))
    verify("matrix", ("matrix", "seed"), [[0, 0, 6, 0, 0, 2]])
    put("features", [1, 2], (2,))
    put("weight", [1, 2, 3, 4], (2, 2))
    put("bias", [1, 1], (2,))
    put("upstream_pair", [1, 2], (2,))
    verify("shared", ("features", "weight", "bias", "upstream_pair"), [[37, 54], [13, 26, 22, 44], [8, 12]])
    put("bias", [-6, -9], (2,))
    verify("reuse", ("features", "weight", "bias", "upstream_pair"), [[205, 298], [27, 84, 40, 124], [44, 66]])
    data.put("index", struct.pack("<q", 1), "int64")
    verify("lookup", ("vector", "matrix", "index", "pair", "seed"),
           [[0, 6, 0], [0, 0, 0, 0, 2, 0], [0, 0]])
    run(store, "tutorial/sample", writes=("nested_input/",))
    run(store, "derivative/nested", ("nested_input/", "seed"), ("nested_gradient/",))
    assert struct.unpack("<8d", data.get("nested_gradient/weights/hidden_weight")) == (0.5, 0, 0, 0, 0, 0, 0, 0)
    assert struct.unpack("<d", data.get("nested_gradient/weights/output_bias")) == (1.0,)
    print("PASS scalar derivatives, overwritten values, broadcast, dynamic shapes, repeated indices and nested weights", flush=True)


def check_gradients(store, data, pytorch):
    def values(key):
        return [value for value, in struct.iter_unpack("<d", data.get(key))]

    def parameters(group):
        return [value for field in fields for value in values(group + field)]

    def step():
        inputs = ("sample/weights/", "sample/input")
        run(store, model + "/forward", inputs, ("prediction", "activation"))
        data.put("value", data.get("prediction"), "float64")
        run(store, "deepx/train/half_squared_error", ("value", "sample/target"), ("loss",))
        run(store, "derivative/deepx/train/half_squared_error", ("value", "sample/target", "one"),
            ("slope", "target_gradient"))
        difference = values("value")[0] - values("sample/target")[0]
        assert values("slope") == [difference] and values("target_gradient") == [-difference]
        data.put("upstream", data.get("slope"), "[1]float64")
        run(store, "derivative/" + model + "/forward", (*inputs, "upstream"), ("gradient/", "input_gradient"))
        run(store, model + "/backward", (*inputs, "activation", "slope"), ("reference/",))
        assert parameters("gradient/") == parameters("reference/")
        run(store, "tutorial/step", ("sample/input", "sample/target", "rate"), ("sample/weights/", "step_loss"))
        assert values("step_loss") == values("loss")
        return values("prediction")[0], values("loss")[0], parameters("gradient/"), parameters("sample/weights/")

    def loss(weights):
        hidden = [max(0, weights[2 * row] * left + weights[2 * row + 1] * right + weights[8 + row])
                  for row in range(4)]
        prediction = sum(value * weight for value, weight in zip(hidden, weights[12:16])) + weights[16]
        return 0.5 * (prediction - target) ** 2

    rate = 0.005
    data.put("one", struct.pack("<d", 1.0), "float64")
    data.put("rate", struct.pack("<d", rate), "float64")
    for signs in (*product((-1, 1), repeat=4), (0, 0, 0, 0)):
        run(store, "tutorial/sample", writes=("sample/",))
        left, right = values("sample/input")
        target, = values("sample/target")
        matrix = values("sample/weights/hidden_weight")
        bias = [sign * (row + 1) - matrix[2 * row] * left - matrix[2 * row + 1] * right
                for row, sign in enumerate(signs)]
        data.put("sample/weights/hidden_bias", struct.pack("<4d", *bias), "[4]float64")
        original = parameters("sample/weights/")
        _, actual_loss, gradient, updated = step()
        assert values("activation") == [max(0, sign * (row + 1)) for row, sign in enumerate(signs)]
        check_close(actual_loss, loss(original))
        assert len(original) == len(gradient) == len(updated) == 17
        if any(signs):
            for index in range(17):
                above, below = original.copy(), original.copy()
                above[index] += 1e-5
                below[index] -= 1e-5
                check_close(gradient[index], (loss(above) - loss(below)) / 2e-5)
        else:
            assert gradient == [0.0] * 16 + [original[16] - target]
        for value, slope, actual in zip(original, gradient, updated):
            check_close(actual, value - rate * slope)
    if pytorch:
        compare_pytorch(data, step)


def check_resume(store, data, expected):
    def weights():
        return tuple(data.get("sample/weights/" + key) for key in fields)

    def train(interrupt):
        run(store, "tutorial/sample", writes=("sample/",))
        inputs = ("sample/input", "sample/target", "rate")
        outputs = ("sample/weights/", "step_loss")
        history = []
        for step in range(8):
            if interrupt and step == 3:
                previous = weights()
                bindings = ["--read=/test/" + key for key in inputs] + ["--write=/test/" + key for key in outputs]
                identifier = test.execute(store, "/lib/tutorial/step", steps=16, bindings=bindings)
                while weights() == previous:
                    test.execute(store, identifier, steps=16)
                assert weights()[-1] == previous[-1]
                assert test.execute(store, identifier) == []
            else:
                run(store, "tutorial/step", inputs, outputs)
            loss, = struct.unpack("<d", data.get("step_loss"))
            check_close(loss, expected[step])
            history.append((loss, weights()))
        return history

    assert train(False) == train(True)
    print("PASS interrupted after a partial parameter update, eight identical losses and weight snapshots", flush=True)


def check_thread_numbers(store):
    with connection(store) as handle:
        library = inference.DecoderLibrary(store, handle, None)
        inference.scalar_input(handle, "/test/binding/prediction", 10.5, "float64")
        inference.scalar_input(handle, "/test/binding/target", 1.5, "float64")
        inference.start(library, "deepx/train/half_squared_error",
                        ["/test/binding/prediction", "/test/binding/target"], ["/test/binding/error"])
        assert inference.read_key(handle, "/test/binding/error", "float64").item() == 40.5
        identifier = (1 << 64) - 1
        inference.scalar_input(handle, "/vthread/‥nextvid", identifier, "uint64")
        assert test.execute(store, "/lib/tutorial/forward", steps=0) == str(identifier)
        inference.scalar_input(handle, "/test/paused", identifier, "uint64")
        assert inference.paused_thread(library, "/test/") == identifier
        position = inference.thread_position(library, identifier)
        assert position.dtype.name == "uint32" and position.tolist() == [1, 1]
        frame = inference.stack_path(identifier)
        assert "‥lib" in inference.members(library, frame)
        assert test.execute(store, str(identifier)) == ["10.5"]
        assert inference.paused_thread(library, "/test/") is None
        inference.release_thread(library, identifier)
    print("PASS uint64 thread and uint32 frame across inference resume", flush=True)


def check_plan(store):
    interface = ctypes.CDLL(str(kvlang / f"lib/libkvlanglayout.{test.extension}"))
    rows, dependencies = inference.forward_table(store.encode(), interface)
    assert inference.tilelang_plan(rows) == (4, fields)
    first, rectify, projection, save = inference.tilelang_path(rows, True)
    for operation, column, change, reason in (
        (projection, -1, dict(name=first[-1].name), "dependencies"),
        (save, -1, dict(name=first[-1].name), "dependencies"),
        (first, -2, dict(kind="[2,4]float64"), "shape"),
        (rectify, 1, dict(kind="[5]float64"), "shape"),
        (save, 1, dict(kind="[1]float64"), "shape"),
        (rectify, 0, dict(name="unknown/_operation"), "unsupported"),
        (rows[0], 1, dict(bits=4 | 128), "parameters"),
        (rows[0], 2, dict(bits=4), "parameters"),
    ):
        original = operation[column]
        operation[column] = replace(original, **change)
        try:
            inference.tilelang_plan(rows)
        except ValueError as error:
            assert reason in str(error), error
        else:
            raise AssertionError(change)
        finally:
            operation[column] = original
    projection[-4] = first[-3]
    try:
        inference.tilelang_plan(rows)
    except ValueError as error:
        assert "arity" in str(error), error
    else:
        raise AssertionError("extra operand")
    linear = project / "lib/linear.kv"
    changed = linear.read_text().replace("<= 0.0", "<= 1.0")
    subprocess.run([tools / "kvlanglayout", "/dev/stdin", store], input=changed, text=True, check=True)
    try:
        inference.forward_table(store.encode(), interface)
    except ValueError as error:
        assert "deepx/relu" in str(error), error
    else:
        raise AssertionError("modified ReLU")
    subprocess.run([tools / "kvlanglayout", linear, store], check=True, stdout=subprocess.DEVNULL)
    print("PASS TileLang checks dependencies, shape, arity, primitive definitions and parameter flags", flush=True)


def check_shapes(store, data):
    def reject(name, reads, writes):
        try:
            run(store, "deepx/" + name, reads, writes)
        except RuntimeError as error:
            assert "deepx/" + name in str(error) and "[assertion-failed]" in str(error), error
        else:
            raise AssertionError((name, reads))

    keys = ("sample/input", "matrix", "sample/weights/hidden_bias")
    data.put("matrix", data.get("sample/weights/hidden_weight"), "[4,2]float64")
    run(store, "deepx/linear", keys, ("layer",))
    previous = data.get("layer")
    for shape in ((2, 4), (8,), (4, 2, 1), (8, 2), (4, 3)):
        data.put("matrix", bytes(8 * prod(shape)), inference.array_type(shape))
        reject("linear", keys, ("layer",))
        assert data.get("layer") == previous
        reject("linear_backward", keys, ("input_gradient", "weight_gradient", "bias_gradient"))
        if len(shape) == 3:
            reject("zeros_like", ("matrix",), ("layer",))
    reject("relu_backward", ("sample/input", "sample/weights/hidden_bias"), ("layer",))
    for field in ("hidden_bias", "output_weight"):
        reject("accumulate", ("sample/weights/hidden_weight", "sample/weights/" + field), ("bad_sum",))
    assert data.get("layer") == previous
    print("PASS incompatible shapes rejected before forward, backward and accumulation writes", flush=True)


def check_lessons(store, pytorch):
    assert run(store, "tutorial/forward") == [[10.5]]
    assert run(store, "tutorial/backward") == [
        [40.5, 9], [9, -18, 9, 9], [0, 0, 0, 0], [0, 0, 0, 0], [27, -54, 27, 27], [9]
    ]
    steps = run(store, "tutorial/train")
    prediction, = steps.pop()
    assert [step for step, _ in steps] == list(range(8))
    losses = [value for _, value in steps] + [0.5 * (prediction - 1.5) ** 2]
    assert all(first > second for first, second in zip(losses, losses[1:]))
    check_close(prediction, 2.1673321936169243)
    with connection(store) as handle:
        test.check(test.space.kvspaceMakeIndex(handle, b"/test/", 6, None, test.text_strict), "/test/")
        data = inference.Definition(handle, test.space, "/test/")
        check_loader(store, data)
        check_shapes(store, data)
        check_derivatives(store, data)
        check_gradients(store, data, pytorch)
        data.put("rate", struct.pack("<d", 0.005), "float64")
        check_resume(store, data, losses)
    print(f"PASS 01–03, 272 numerical gradients, ReLU at zero, 289 updates, loss {losses[0]} -> {losses[-1]}", flush=True)
    return losses


@contextmanager
def measure_storage(store):
    with tempfile.TemporaryFile(mode="w+") as report:
        statistics = {}
        with test.holder(store, report):
            yield statistics
        report.seek(0)
        statistics.update(item.split("=") for item in report.read().split()[2:])
    assert statistics["allocations"] == statistics["released"], statistics
    assert int(statistics["peak_capacity_bytes"]) >= int(statistics["peak_tensor_bytes"]), statistics


def measure_forward(store, data, profiler, directory):
    inputs = data.get("sample/input") + b"".join(data.get("loaded/" + field) for field in fields)
    bindings = []
    for number, (value,) in enumerate(struct.iter_unpack("8s", inputs)):
        key = f"feature{number}"
        data.put(key, value, "float64")
        bindings.append("--read=/test/" + key)
    for entry, operations in (
        ("evaluate", ("_linear2x4", "_relu4", "_linear4x1")),
        ("evaluate_partial", ("_linear_relu2x4", "_linear4x1")),
        ("evaluate_entire", ("_linear_relu_linear2x4x1",)),
        ("evaluate_saved", ("_linear_relu_linear2x4x1_save",)),
    ):
        trace = directory / entry
        command = [profiler, "--export-profile", trace, tools / "kvlang", "call", store, "/lib/" + entry,
                   *bindings, "--write=/test/" + entry]
        saved = entry == "evaluate_saved"
        if saved:
            command.extend(f"--write=/test/unit{index}" for index in range(4))
        with measure_storage(store) as statistics:
            subprocess.run(command, check=True, timeout=60)
        assert struct.unpack("<d", data.get(entry)) == (10.5,)
        transfers, activities, durations = inference.device_activities(trace)
        expected = [(1, 16), (1, 64), (1, 32), (1, 32), (1, 8), (2, 8)]
        if saved:
            expected.append((2, 32))
            assert struct.unpack("<4d", b"".join(data.get(f"unit{index}") for index in range(4))) == (1, 0, 0, 3)
        assert sorted(transfers) == sorted(expected), transfers
        assert activities == dict.fromkeys(operations, 1), activities
        tensors = 5 + len(operations) + saved
        assert int(statistics["allocations"]) == tensors, statistics
        assert int(statistics["peak_tensor_bytes"]) == 160 + 32 * (tensors - 6), statistics
        print(f"PASS {entry}, {activities}, 152 bytes uploaded, {40 if saved else 8} bytes downloaded, "
              f"{sum(durations.values())} ns, {statistics}")


def verify_width(store, width, gpu):
    shapes = inference.layer_shapes(width)
    weights = "\n".join(f"        {name}:{inference.array_type(shape)}" for name, shape in zip(fields, shapes[1:]))
    command = tools / "kvlanglayout"

    def layout(source):
        subprocess.run([command, "/dev/stdin", store], input=source, text=True, check=True, stdout=subprocess.DEVNULL)

    layout(f"lib {model}/ {{\n    def Weights/ {{\n{weights}\n    }}\n}}")
    for source in ("lib/linear.kv", "lib/model/mlp/forward.kv"):
        subprocess.run([command, project / source, store], check=True, stdout=subprocess.DEVNULL)
    interface = ctypes.CDLL(str(kvlang / f"lib/libkvlanglayout.{test.extension}"))
    plan = inference.plan_forward(store.encode(), interface, False)
    assert len(plan.implementations) == 2 and plan.implementations[-1][3] == ((1,), (width,))
    with connection(store) as handle:
        for name, _, inputs, outputs, _ in plan.implementations:
            check_operator_parameters(handle, f"{model}/_forward/_{name}", list(map(inference.array_type, inputs)),
                                      list(map(inference.array_type, outputs)))
        definition = test.Definition(handle, model + "/forward")
        source = definition.read(b".src")
        test.check(test.space.kvspaceMakeIndex(handle, b"/test/", 6, None, test.text_strict), "/test/")
        data = inference.Definition(handle, test.space, "/test/")
        prepare_differentiation(store)
        data.put("function", (model + "/forward").encode("utf-32le"), "[]char/utf32")
        run(store, "deepx/train/differentiate", ("function",), ("reverse",))
        reverse = data.get("reverse").decode("utf-32le")
        assert reverse == "derivative/" + model + "/forward", reverse
        data.put("weights/", b"", "/lib/" + model + "/Weights/")
        values = ([1.0, -2.0], [1, 1] * width, range(width), [2] * width, [0.5])
        for name, shape, numbers in zip(("input", *("weights/" + key for key in fields)), shapes, values):
            data.put(name, struct.pack(f"<{len(numbers)}d", *numbers), inference.array_type(shape))
        activation = tuple(max(0, index - 1) for index in range(width))
        inputs = ("weights/", "input")
        outputs = ("output", "activation")

        run(store, model + "/forward", inputs, outputs)
        assert struct.unpack(f"<{width}d", data.get("activation")) == activation
        assert struct.unpack("<d", data.get("output")) == (0.5 + 2 * sum(activation),)
        data.put("seed", struct.pack("<d", 1.0), "[1]float64")
        run(store, reverse, (*inputs, "seed"), ("gradient/", "input_gradient"))
        slopes = [2 if value > 0 else 0 for value in activation]
        assert struct.unpack("<2d", data.get("input_gradient")) == (sum(slopes),) * 2
        expected = ([value for slope in slopes for value in (slope, -2 * slope)], slopes, activation, (1,))
        for name, values in zip(fields, expected):
            assert struct.unpack(f"<{len(values)}d", data.get("gradient/" + name)) == tuple(values), name
        if gpu:
            inference.publish_operators(store.encode(), handle, test.space, test.cuda_target(), plan)
            uploads = "\n".join(f"    (*device)/{field} = cuda/_h2d((*weights)/{field})" for field in fields)
            layout(f"""def upload(*{model}/Weights/ #weights) -> (*{model}/Weights/ #device) {{
{uploads}
}}
def test_forward(*{model}/Weights/ #weights, *[2]float64 #input) -> (*[1]float64 #output, optional *[{width}]float64 #activation) {{
    device/:{model}/Weights/ = upload(*weights/)
    features:[2]float64 = cuda/_h2d(*input)
    if (isnullptr(activation)) {{
        prediction:[1]float64, _ = deepx/slots/forward(device/, features)
        *output = cuda/_d2h(prediction)
    }} else {{
        result:[1]float64, saved:[{width}]float64 = deepx/slots/forward(device/, features)
        *output = cuda/_d2h(result)
        *activation = cuda/_d2h(saved)
    }}
}}""")
            for destination, retained in (("_", 0), ("device_activation", width)):
                with measure_storage(store) as statistics:
                    run(store, "test_forward", inputs, ("device_output", destination))
                assert data.get("device_output") == data.get("output")
                assert int(statistics["allocations"]) == 6 + bool(retained), statistics
                assert int(statistics["peak_tensor_bytes"]) == (4 + 4 * width + retained) * 8, statistics
            assert data.get("device_activation") == data.get("activation")
        return source


def check_widths(gpu):
    sources = set()
    for width in (1, 3, 7, 16):
        with tempfile.TemporaryDirectory() as directory:
            store = f"shm://{directory}/library"
            kernels = ("_assert", "_copy", "struct/_new", "ndarray/_at", "ndarray/_set", "ndarray/_numel", "ndarray/_shape",
                       "ndarray/_copy", "ndarray/_fill", "string/_encode", "string/_cmp", "cuda/_h2d", "cuda/_d2h")
            subprocess.run([tools / "rwkernellayout", store, "clang",
                            *(kvlang / "rwkernel" / (name + ".c") for name in kernels)], check=True)
            sources.add(verify_width(store, width, gpu))
    assert len(sources) == 1
    device = "CPU and CUDA" if gpu else "CPU and TileLang layout"
    print(f"PASS identical forward source at widths 1, 3, 7 and 16, {device}, all automatic CPU gradients", flush=True)


def check_mixed_training(store, data):
    prepare_training(store)
    data.put("rate", struct.pack("<d", 0.005), "float64")
    inputs = ("sample/input", "sample/target", "rate")
    maximum = 0.0

    def compare(left, right):
        nonlocal maximum
        actual, expected = data.get(left), data.get(right)
        assert len(actual) == len(expected) and actual, left
        for (first,), (second,) in zip(struct.iter_unpack("<d", actual), struct.iter_unpack("<d", expected)):
            assert isclose(first, second, rel_tol=1e-12, abs_tol=1e-12), (left, first, second)
            maximum = max(maximum, abs(first - second))

    with measure_storage(store) as statistics:
        for _ in range(8):
            run(store, "tutorial/cuda_predict", ("loaded/", "sample/input"), ("prediction",))
            run(store, "tutorial/update_from_prediction", (*inputs, "prediction"), ("loaded/", "mixed_loss"))
            run(store, "tutorial/step", inputs, ("sample/weights/", "cpu_loss"))
            compare("mixed_loss", "cpu_loss")
            for field in fields:
                compare("loaded/" + field, "sample/weights/" + field)
        run(store, "tutorial/cuda_predict", ("loaded/", "sample/input"), ("prediction",))
        run(store, model + "/forward", ("sample/weights/", "sample/input"), ("cpu_prediction", "_"))
        compare("prediction", "cpu_prediction")
        check_close(struct.unpack("<d", data.get("prediction"))[0], 2.1673321936169243)
    assert int(statistics["allocations"]) == 9 * 6, statistics
    print(f"PASS CUDA forward and automatic CPU backward, 8 losses and 136 weights, max error {maximum:.3g}", flush=True)


def check_operator_parameters(handle, name, reads, writes):
    definition = test.Definition(handle, name)
    effects = {"r": 0, "R": 8, "w": 128, "W": 0, "rw": 130, "rW": 2, "Rw": 138, "RW": 10}
    for direction, types in ((-1, reads), (1, writes)):
        for index, declaration in enumerate(types, 1):
            column = direction * index
            slot = definition.read(f".param/@[2]int32:0,{column}".encode())
            marker, _, kind = declaration.rpartition(" ")
            flags = effects[marker or ("R" if direction < 0 else "W")]
            assert slot[0] == flags and slot[1 : slot.index(0, 1)].decode() == kind, (
                name, column, declaration, slot
            )
        end = f".param/@[2]int32:0,{direction * (len(types) + 1)}".encode()
        assert test.space.kvspaceResolveOffset(*definition.path(end), ctypes.byref(test.length())) == -errno.ENOENT


def check_cuda(profiler):
    with tempfile.TemporaryDirectory() as directory:
        store = f"shm://{directory}/library"
        target = test.cuda_target()
        interface = ctypes.CDLL(str(kvlang / f"lib/libkvlanglayout.{test.extension}"))
        plan = inference.layout(store.encode(), interface, True)
        with connection(store) as handle:
            kernels = inference.publish_operators(store.encode(), handle, test.space, target, plan)
            for transfer in ("cuda/_h2d", "cuda/_d2h"):
                assert test.Definition(handle, transfer).read(b".implementation/cpu/c/target") == b"slot"
            sources = f".src/{target.architecture.decode()}"
            for name, _, inputs, outputs, _ in plan.implementations:
                definition, key, _ = kernels[name]
                operator = f"{model}/_forward/_{name}"
                check_operator_parameters(handle, operator, list(map(inference.array_type, inputs)),
                                          list(map(inference.array_type, outputs)))
                declaration = f"// def {operator}("
                assert definition.get(f"{sources}/cuda/{name}.cu").startswith(declaration.encode())
                assert definition.get(f"{sources}/tilelang/{name}.py")
                assert definition.get(".isa") == target.architecture
                assert definition.get(key.rsplit("/", 1)[0] + "/target") == b"compute"
            inference.verify_operators(store.encode(), handle, kernels, target, profiler, plan.dependencies)
            test.check(test.space.kvspaceMakeIndex(handle, b"/test/", 6, None, test.text_strict), "/test/")
            data = inference.Definition(handle, test.space, "/test/")
            load_sample(store, data)
            command = [tools / "kvlang", "call", store, "/lib/tutorial/cuda_predict", "--read=/test/loaded/",
                       "--read=/test/sample/input", "--write=/test/prediction"]
            with test.holder(store):
                subprocess.run(command, check=True, timeout=60)
            assert struct.unpack("<d", data.get("prediction")) == (10.5,)
            if profiler:
                measure_forward(store, data, profiler, Path(directory))
            print("PASS Safetensors to CUDA, prediction 10.5", flush=True)
            check_mixed_training(store, data)


def measure_feedforward(directory, profiler, compile_cpu):
    from statistics import median
    from time import perf_counter
    from tokenizers import Tokenizer

    inference.runtime_engine()
    geometry = inference.geometry_for(directory)
    prompt = Tokenizer.from_file(str(directory / "tokenizer.json")).encode(
        "The capital of France is", add_special_tokens=False
    ).ids
    def duration(library):
        samples = []
        for _ in range(4):
            repeated, cached, elapsed = inference.generate(library, prefix, prompt, 8, reuse=False)
            assert not cached and repeated.tolist() == tokens.tolist()
            samples.append(elapsed)
        return median(samples[1:]) * 1000

    with tempfile.TemporaryDirectory() as workspace:
        store = f"shm://{workspace}/library"
        with connection(store) as handle:
            library = inference.DecoderLibrary(store, handle, geometry)
            started = perf_counter()
            inference.place_model(library, layout_only=False, report=subprocess.DEVNULL)
            if compile_cpu:
                subprocess.run([tools / "v9", "compile", store, "/lib/deepx/", "--rwfunc-only"],
                               stdout=subprocess.DEVNULL, check=True)
            compiled = perf_counter()
            with measure_storage(store) as statistics:
                weights = inference.prepare_weights(library, directory, None)
                loaded = perf_counter()
                prefix = "/measure/"
                allocation = inference.initialize_session(library, prefix)
                tokens, cached, _ = inference.generate(library, prefix, prompt, 8, reuse=False, profiler=profiler)
                assert not cached
                standalone = duration(library)
                with test.execution_channel(store) as submit:
                    resident = duration(replace(library, submit=submit))
                inference.drop_session(handle, prefix, allocation)
                inference.release_weights(library, weights)
    layout = "Q8_0" if geometry.quantized else "float16/e8m7"
    print(f"PASS {geometry.family} {geometry.hidden} x {geometry.intermediate}, {layout}, "
          f"compile and publish {compiled - started:.3f} s, load {loaded - compiled:.3f} s, "
          f"standalone median {standalone:.3f} ms, resident median {resident:.3f} ms, {statistics}", flush=True)
    inference.verify_cpu_tokens(directory, geometry, {"measure": dict(prompt=prompt, generated=tokens)})


def check_inference_layout(geometry):
    with tempfile.TemporaryDirectory() as directory:
        store = f"shm://{directory}/library"
        with connection(store) as handle:
            library = inference.DecoderLibrary(store, handle, geometry)
            try:
                inference.place_model(library, layout_only=True, report=subprocess.PIPE)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(geometry, error.stderr) from error
            assert replace(geometry, lanes=1, context=512).published(handle) == geometry
            groups = [inference.decoder_operations(geometry)]
            if geometry.draft:
                groups.append(inference.draft_operations(geometry))
            for operations in groups:
                for name, operation in operations.items():
                    operator = operation.path(name)
                    owner = test.Definition(handle, operation.function)
                    assert (operator + "(").encode() in owner.read(b".src"), operation.function
                    check_operator_parameters(handle, operator, operation.reads, operation.writes)
            source = test.Definition(handle, geometry.inference + "/generate").read(b".src").decode()
    assert f"context_capacity:int64 = {geometry.context}" in source
    assert f"vocabulary_size:int64 = {geometry.vocabulary}" in source
    assert geometry.cache in source
    if geometry.lanes > 1:
        assert f"lane_count:int64 = {geometry.lanes}" in source
    else:
        assert f"verification_rows:int64 = {8 if geometry.draft else 4}" in source


def check_cuda_registration():
    geometry = inference.samples["qwen2"]
    sources = inference.decoder_definitions(geometry, inference.decoder_operations(geometry))
    name, source = sources[0]
    with tempfile.TemporaryDirectory() as directory:
        store = f"shm://{directory}/library"
        with connection(store) as handle:
            try:
                inference.register_cuda_sources(store, [sources[0], (sources[1][0], source)], subprocess.PIPE)
            except subprocess.CalledProcessError as error:
                assert b"file name must match" in error.stderr, error.stderr
                assert all(not Path(filename).exists() for filename in error.cmd[3:])
            else:
                raise AssertionError("accepted CUDA source under another operation's name")
            key = f"/lib/{name}".encode()
            assert test.space.kvspaceResolveOffset(handle, key, len(key), None, test.text_strict,
                                                   ctypes.byref(test.length())) == -errno.ENOENT

            def register():
                inference.register_cuda_sources(store, sources)
                times = []
                for operation, code in sources:
                    definition = test.Definition(handle, operation)
                    filename = operation.rsplit("/_", 1)[1]
                    assert definition.read(f".src/gpu/nvidia/cuda/{filename}.cu".encode()) == code.encode()
                    times.append(definition.read(".implementation/gpu/nvidia/cuda/‥ctime".encode()))
                return times

            assert register() == register()


def check_inference_layouts():
    check_cuda_registration()
    count = 0
    for model_shape, lanes in product(inference.supported_shapes, (1, 2, 4, 8)):
        for context in inference.context_sizes:
            if lanes * model_shape.layers * 2 * context * model_shape.keys * 4 >= 2**32:
                break
            base = replace(model_shape, context=context, lanes=lanes)
            check_inference_layout(base)
            count += 1
            if base.supports_draft:
                check_inference_layout(replace(base, draft=inference.DFlash2(Path("dflash2"))))
                count += 1
    print(f"PASS 05, {count} inference layouts", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v9", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--nvprof", type=Path)
    parser.add_argument("--pytorch", action="store_true")
    parser.add_argument("--layouts", action="store_true")
    parser.add_argument("--feedforward", type=Path)
    options = parser.parse_args()
    if options.feedforward:
        if not options.nvprof:
            parser.error("--feedforward requires --nvprof")
        return measure_feedforward(options.feedforward.resolve(), options.nvprof, options.v9)
    if options.cuda or options.nvprof:
        check_cuda(options.nvprof)
    check_widths(options.cuda or options.nvprof is not None)
    with tempfile.TemporaryDirectory() as directory:
        store = f"shm://{directory}/library"
        prepare(store)
        check_plan(store)
        check_transform(store)
        expected = check_lessons(store, options.pytorch)
        if options.v9:
            command = [tools / "v9", "compile", store, "/lib/deepx/", "--rwfunc-only"]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            for name in ("_relu", "train/_half_squared_error", "train/_gradient_descent"):
                assert f"/lib/deepx/{name}/cpu/" in result.stdout, result.stderr
            assert f"/lib/{model}/update/.region/" in result.stdout, result.stderr
            result = subprocess.run([tools / "v9", "compile", store, "/lib/derivative/", "--rwfunc-only"],
                                    capture_output=True, text=True, check=True)
            assert "/lib/derivative/deepx/train/_half_squared_error/cpu/" in result.stdout, result.stderr
            for name in ("_polynomial", "_overwrite", "_ratio"):
                assert f"/lib/derivative/{name}/cpu/" in result.stdout, result.stderr
            assert check_lessons(store, options.pytorch) == expected
        check_thread_numbers(store)
    if options.layouts:
        check_inference_layouts()


if __name__ == "__main__":
    main()
