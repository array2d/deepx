import argparse
import csv
from contextlib import ExitStack, contextmanager
import ctypes
from dataclasses import dataclass, replace
import errno
import inspect
import json
from functools import cache, lru_cache
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Optional

deepx = Path(__file__).resolve().parents[2] / "lib"
project = deepx.parents[1] / "kvlang"
sys.path.insert(0, str(project))
tutorial = deepx.parent / "tutorial"


def rwkernel_group(function):
    library, name = function.rsplit("/", 1)
    return f"{library}/_{name}"


mlp_group = rwkernel_group("deepx/model/mlp/forward")


def layer_shapes(width):
    return ((2,), (width, 2), (width,), (1, width), (1,))


shapes = layer_shapes(4)


def operators(width):
    dimensions = layer_shapes(width)
    hidden = dimensions[:3]
    output = dimensions[2:]
    return (
        (f"linear2x{width}", linear, hidden, ((width,),), (2, width, False)),
        (f"relu{width}", relu, ((width,),), ((width,),), (width,)),
        (f"linear{width}x1", linear, output, ((1,),), (width, 1, False)),
        (f"linear_relu2x{width}", linear, hidden, ((width,),), (2, width, True)),
        (f"linear_relu_linear2x{width}x1", linear_relu_linear, dimensions, ((1,),), (2, width, 1, False)),
        (f"linear_relu_linear2x{width}x1_save", linear_relu_linear, dimensions, ((1,), (width,)), (2, width, 1, True)),
    )


def array_type(shape):
    return "[" + ",".join(map(str, shape)) + "]float64"


def caller():
    names = []
    body = ["    host/:deepx/model/mlp/Weights/ = {}"]
    destinations = ["input:[2]float64", "host/hidden_weight", "host/hidden_bias", "host/output_weight", "host/output_bias"]
    for number, (shape, destination) in enumerate(zip(shapes, destinations)):
        arguments = [f"input{number}_{index}" for index in range(math.prod(shape))]
        names.extend(arguments)
        values = ", ".join(f"*{argument}" for argument in arguments)
        body.append(f"    {destination} = ndarray/_fill({values})")
    body.append("    tensor0:[2]float64 = cuda/_h2d(input)")
    body.append("    weights/:deepx/model/mlp/Weights/ = deepx/model/mlp/upload(host/)")
    parameters = ", ".join(f"*float64 #{name}" for name in names)
    statements = "\n".join(body)
    outputs = ", ".join(f"*float64 #value{index}" for index in range(8))
    observe = "\n".join(
        f"    *value{index} = {source}[{index % 4}]" for index, source in enumerate(["linear"] * 4 + ["activated"] * 4)
    )
    def evaluate(entry, function, save=False):
        activation, writes, readback = "", "", ""
        if function == "forward":
            activation = ", retained:[4]float64" if save else ", _"
        if save:
            writes = "".join(f", *float64 #unit{index}" for index in range(4))
            readback = "    values:[4]float64 = cuda/_d2h(retained)\n"
            readback += "".join(f"    *unit{index} = values[{index}]\n" for index in range(4))
        return f"""def {entry}({parameters}) -> (*float64 #result{writes}) {{
{statements}
    prediction:[1]float64{activation} = deepx/slots/{function}(weights/, tensor0)
    host_result:[1]float64 = cuda/_d2h(prediction)
    *result = host_result[0]
{readback}}}
"""

    separate = evaluate("evaluate", "separate")
    partial = evaluate("evaluate_partial", "partial")
    entire = evaluate("evaluate_entire", "forward")
    saved = evaluate("evaluate_saved", "forward", save=True)
    return separate + partial + entire + saved + f"""def inspect_layers({parameters}) -> ({outputs}) {{
{statements}
    hidden:[4]float64 = {mlp_group}/_linear2x4(tensor0, weights/hidden_weight, weights/hidden_bias)
    activation:[4]float64 = {mlp_group}/_relu4(hidden)
    linear:[4]float64 = cuda/_d2h(hidden)
    activated:[4]float64 = cuda/_d2h(activation)
{observe}
}}
def separate_handoff() -> () {{
    sample/:tutorial/Sample/ = tutorial/sample()
    input:[2]float64 = cuda/_h2d(sample/input)
    weights/:deepx/model/mlp/Weights/ = deepx/model/mlp/upload(sample/weights/)
    prediction:[1]float64 = deepx/slots/separate(weights/, input)
    result:[1]float64 = cuda/_d2h(prediction)
    println(result[0])
}}
"""


def check(status, operation):
    if status:
        raise OSError(-status, f"{operation}: {os.strerror(-status)}")


@dataclass(frozen=True)
class ForwardSlot:
    name: str
    kind: str
    bits: int
    line: int
    column: int


@dataclass(frozen=True)
class TileLangPlan:
    implementations: tuple
    dependencies: tuple


def forward_table(store, interface):
    pointer = ctypes.c_void_p
    size = ctypes.c_size_t
    integer = ctypes.c_int32
    visitor = ctypes.CFUNCTYPE(None, pointer, ctypes.c_uint32, integer, pointer, size, pointer, size,
                              ctypes.c_uint64, integer, integer, pointer, size)
    rows = {}

    @visitor
    def accept(context, row, column, name, length, kind, count, value, line, position, characters, character_count):
        rows.setdefault(row, {})[column] = ForwardSlot(
            ctypes.string_at(name, length).decode(), ctypes.string_at(kind, count).decode(), value, line, position
        )

    interface.kvlangLayoutOpenLibrary.restype = pointer
    space = pointer()
    handle = pointer(interface.kvlangLayoutOpenLibrary(store, ctypes.byref(space)))
    if not handle:
        raise RuntimeError("kvlangLayoutOpenLibrary failed")
    message = ctypes.create_string_buffer(4096)
    try:
        library = space_interface("dylib" if sys.platform == "darwin" else "so")
        sources = ("deepx/model/mlp/forward", "deepx/linear", "deepx/relu")
        definitions = {name: Definition(space, library, f"/lib/{name}/") for name in sources}
        dependencies = tuple((name, struct.unpack("<q", definition.get("‥ctime"))[0])
                             for name, definition in definitions.items())
        primitives = (deepx / "linear.kv").read_bytes()
        for name in sources[1:]:
            source = definitions[name].get(".src")
            if not source.startswith(f"def {name.split('/')[-1]}(".encode()) or source not in primitives:
                raise ValueError(f"{name}: no TileLang rule for this definition")
        status = interface.kvlangLayoutVisitFunction(handle, sources[0].encode(), None, accept, message, len(message))
        if status < 0:
            raise ValueError(message.value.decode())
        return rows, dependencies
    finally:
        interface.kvlangLayoutCloseLibrary(handle)


def tilelang_path(rows, save):
    calls = []
    conditions = {}
    row = 1
    while True:
        slots = rows[row]
        entry = slots[0]
        operation = entry.name
        successor = row + 1
        if operation == "_return":
            return calls
        if operation == "_goto":
            successor = slots[-1].bits
        elif operation == "_isnullptr" and slots[-1].name == "[0,2]":
            conditions[slots[1].name] = not save
        elif operation == "_not" and slots[-1].name in conditions:
            conditions[slots[1].name] = not conditions[slots[-1].name]
        elif operation == "_branch" and slots[-1].name in conditions:
            successor = slots[-2 if conditions[slots[-1].name] else -3].bits
        elif operation in ("deepx/linear", "deepx/relu", "ndarray/_copy"):
            calls.append(slots)
        else:
            raise ValueError(f"deepx/model/mlp/forward:{entry.line}:{entry.column}: unsupported TileLang operation {operation}")
        if successor <= row:
            raise ValueError(f"deepx/model/mlp/forward:{row}: TileLang requires a forward-only path")
        row = successor


def tilelang_plan(rows):
    optional, pointer, required_read = 1, 4, 8
    parameters = {column: (slot.kind, slot.bits & ~required_read if column < 0 else slot.bits)
                  for column, slot in rows[0].items()}
    if parameters != {-1: ("/lib/deepx/model/mlp/Weights/", pointer), -2: ("[2]float64", pointer),
                      1: ("[1]float64", pointer), 2: ("[]float64", pointer | optional)}:
        raise ValueError("deepx/model/mlp/forward: incompatible parameters for TileLang")
    inference = tilelang_path(rows, False)
    training = tilelang_path(rows, True)
    if ([call[0].name for call in inference] != ["deepx/linear", "deepx/relu", "deepx/linear"] or training[:-1] != inference
            or training[-1][0].name != "ndarray/_copy"):
        raise ValueError("deepx/model/mlp/forward: expected two linear layers with one optional activation consumer")
    first, rectify, last = inference
    save = training[-1]
    if (set(first) != {-3, -2, -1, 0, 1} or set(last) != set(first)
            or set(rectify) != {0, 1} or set(save) != {-1, 0, 1}):
        raise ValueError("deepx/model/mlp/forward: incompatible operation arity")
    hidden = first[1].name
    if (first[-1].name != "*[0,-2]" or hidden.startswith("*") or rectify[1].name != hidden
            or last[-1].name != hidden or last[1].name != "*[0,1]" or save[-1].name != hidden or save[1].name != "*[0,2]"):
        raise ValueError("deepx/model/mlp/forward: incompatible input, hidden or activation dependencies")
    dimensions = re.fullmatch(r"\[([1-9][0-9]*)\]float64", first[-3].kind)
    if not dimensions:
        raise ValueError("deepx/model/mlp/forward: TileLang requires a fixed hidden dimension")
    width = int(dimensions[1])
    tensors = (first[-1], first[-2], first[-3], last[-2], last[-3])
    if (tuple(slot.kind for slot in tensors) != tuple(map(array_type, layer_shapes(width)))
            or last[1].kind != "[1]float64"
            or any(slot.kind not in ("[]float64", first[-3].kind)
                   for slot in (first[1], rectify[1], last[-1], save[-1], save[1]))):
        raise ValueError("deepx/model/mlp/forward: incompatible matrix, bias or output shape")
    prefix = "*[0,-1]/"
    if not all(slot.name.startswith(prefix) and slot.name[len(prefix):].isidentifier() for slot in tensors[1:]):
        raise ValueError("deepx/model/mlp/forward: expected weight fields")
    return width, tuple(slot.name[len(prefix):] for slot in tensors[1:])


def tilelang_program(width, fields, implementations):
    entire, training = (entry[0] for entry in implementations[-2:])
    hidden = f"[{width}]float64"
    weights = [f"(*weights)/{field}" for field in fields]
    first = ", ".join(["*input", *weights[:2]])
    last = ", ".join(weights[2:])
    parameters = "*deepx/model/mlp/Weights/ #weights, *[2]float64 #input"
    result = "*[1]float64 #output"
    source = f"""def deepx/slots/forward({parameters}) -> ({result}, optional *{hidden} #activation) {{
    if (isnullptr(activation)) {{
        *output = {mlp_group}/_{entire}({first}, {last})
    }} else {{
        *output, *activation = {mlp_group}/_{training}({first}, {last})
    }}
}}
"""
    if len(implementations) > 2:
        linear, rectify, projection, partial = (entry[0] for entry in implementations[:-2])
        source += f"""def deepx/slots/separate({parameters}) -> ({result}) {{
    hidden:{hidden} = {mlp_group}/_{linear}({first})
    activation:{hidden} = {mlp_group}/_{rectify}(hidden)
    *output = {mlp_group}/_{projection}(activation, {last})
}}
def deepx/slots/partial({parameters}) -> ({result}) {{
    activation:{hidden} = {mlp_group}/_{partial}({first})
    *output = {mlp_group}/_{projection}(activation, {last})
}}
"""
    return source


def layout(store, interface, testing):
    command = project / "bin/kvlanglayout"
    subprocess.run(
        [
            project / "bin/rwkernellayout",
            store,
            "clang",
            "rwkernel/_assert.c",
            "rwkernel/_copy.c",
            "rwkernel/stdio/_write.c",
            "rwkernel/stdio/_writeerror.c",
            "rwkernel/struct/_new.c",
            "rwkernel/ndarray/_at.c",
            "rwkernel/ndarray/_fill.c",
            "rwkernel/ndarray/_numel.c",
            "rwkernel/ndarray/_shape.c",
            "rwkernel/ndarray/_copy.c",
            "rwkernel/ndarray/_set.c",
            "rwkernel/ndarray/_reinterpret.c",
            "rwkernel/ndarray/_reshape.c",
            "rwkernel/networld/fs/_read.c",
            "rwkernel/string/_encode.c",
            "rwkernel/string/_cmp.c",
            deepx / "safetensors/_tensor.c",
            "rwkernel/cuda/_h2d.c",
            "rwkernel/cuda/_d2h.c",
        ],
        cwd=project,
        check=True,
    )
    model = deepx / "model/mlp"
    for path in (project / "stdlib/print.kv", deepx / "linear.kv", model / "loader.kv", model / "forward.kv"):
        subprocess.run([command, path, store], check=True, stdout=subprocess.DEVNULL)
    plan = plan_forward(store, interface, testing)
    for path in (tutorial / "mlp.kv", tutorial / "04-cuda.kv"):
        subprocess.run([command, path, store], check=True, stdout=subprocess.DEVNULL)
    if testing:
        subprocess.run([command, "/dev/stdin", store], input=caller(), text=True, check=True)
    return plan


def plan_forward(store, interface, testing):
    rows, dependencies = forward_table(store, interface)
    width, fields = tilelang_plan(rows)
    implementations = operators(width)
    if not testing:
        implementations = implementations[-2:]
    message = ctypes.create_string_buffer(4096)
    for name, _, dimensions, outputs, _ in implementations:
        reads = (ctypes.c_char_p * len(dimensions))(*(array_type(shape).encode() for shape in dimensions))
        writes = (ctypes.c_char_p * len(outputs))(*(array_type(shape).encode() for shape in outputs))
        status = interface.kvlangLayoutDefineRwkernel(
            store,
            f"{mlp_group}/_{name}".encode(),
            reads,
            len(reads),
            writes,
            len(writes),
            (ctypes.c_uint8 * len(reads))(*([8] * len(reads))),
            None,
            0,
            message,
            len(message),
        )
        if status:
            raise ValueError(message.value.decode())
    program = tilelang_program(width, fields, implementations)
    if interface.kvlangLayoutCode(program.encode(), store, None, 0, message, len(message)):
        raise ValueError(message.value.decode())
    print(f"layout: deepx/model/mlp/forward, width={width}, TileLang entries={len(implementations)}", flush=True)
    return TileLangPlan(implementations, dependencies)


def linear(name, inputs, outputs, rectify):
    import tilelang.language as T

    @T.prim_func
    def compute(
        read1_features: T.Tensor((inputs,), "float64"),
        read2_weight: T.Tensor((outputs, inputs), "float64"),
        read3_bias: T.Tensor((outputs,), "float64"),
        write1_result: T.Tensor((outputs,), "float64"),
    ):
        with T.Kernel(T.ceildiv(outputs, 128), threads=128, name=name) as block:
            column = block * 128 + T.get_thread_binding()
            if column < outputs:
                total = T.alloc_local((1,), "float64")
                total[0] = read3_bias[column]
                for index in T.unroll(inputs):
                    total[0] += read1_features[index] * read2_weight[column, index]
                if rectify:
                    total[0] = T.max(total[0], T.float64(0))
                write1_result[column] = total[0]

    return compute


def linear_relu_linear(name, inputs, width, outputs, save):
    import tilelang.language as T

    @T.macro
    def project(read1_features, read2_weight, read3_bias, read4_weight, read5_bias, write1_result, write2_activation):
        with T.Kernel(T.ceildiv(outputs, 128), threads=128, name=name) as block:
            row = block * 128 + T.get_thread_binding()
            if row < outputs:
                total = T.alloc_local((1,), "float64")
                activation = T.alloc_local((1,), "float64")
                total[0] = read5_bias[row]
                for hidden in T.unroll(width):
                    activation[0] = read3_bias[hidden]
                    for column in T.unroll(inputs):
                        activation[0] += read1_features[column] * read2_weight[hidden, column]
                    activation[0] = T.max(activation[0], T.float64(0))
                    if save:
                        if row == 0:
                            write2_activation[hidden] = activation[0]
                    total[0] += activation[0] * read4_weight[row, hidden]
                write1_result[row] = total[0]

    if save:
        @T.prim_func
        def training(
            read1_features: T.Tensor((inputs,), "float64"),
            read2_weight: T.Tensor((width, inputs), "float64"),
            read3_bias: T.Tensor((width,), "float64"),
            read4_weight: T.Tensor((outputs, width), "float64"),
            read5_bias: T.Tensor((outputs,), "float64"),
            write1_result: T.Tensor((outputs,), "float64"),
            write2_activation: T.Tensor((width,), "float64"),
        ):
            project(read1_features, read2_weight, read3_bias, read4_weight, read5_bias, write1_result, write2_activation)

        return training

    @T.prim_func
    def compute(
        read1_features: T.Tensor((inputs,), "float64"),
        read2_weight: T.Tensor((width, inputs), "float64"),
        read3_bias: T.Tensor((width,), "float64"),
        read4_weight: T.Tensor((outputs, width), "float64"),
        read5_bias: T.Tensor((outputs,), "float64"),
        write1_result: T.Tensor((outputs,), "float64"),
    ):
        project(read1_features, read2_weight, read3_bias, read4_weight, read5_bias, write1_result, write1_result)

    return compute


def relu(name, width):
    import tilelang.language as T

    @T.prim_func
    def compute(read1_features: T.Tensor((width,), "float64"), write1_result: T.Tensor((width,), "float64")):
        with T.Kernel(T.ceildiv(width, 128), threads=128, name=name) as block:
            index = block * 128 + T.get_thread_binding()
            if index < width:
                write1_result[index] = T.max(read1_features[index], T.float64(0))

    return compute


def lower_operator(name, factory, parameters, architecture):
    import tilelang

    target = tilelang.tvm.target.Target({"kind": "cuda", "arch": architecture})
    arguments = (f"_{name}", *parameters)
    python = inspect.getsource(factory) + f"\nprogram = {factory.__name__}{arguments!r}\n"
    function = factory(*arguments)
    lowered = tilelang.lower(function, target=target)
    (device,) = lowered.device_mod.functions.values()
    expected = [function.buffer_map[slot].name for slot in function.params]
    actual = [slot.name for slot in device.params]
    if actual != expected:
        raise ValueError(f"{name} device parameters {actual} differ from the declared order {expected}")
    return python.encode(), lowered.kernel_source


def space_interface(extension):
    library = ctypes.CDLL(str(project / f"lib/libkvspace.{extension}"))
    path = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
    library.kvspaceXvalueInProcessAddress.restype = ctypes.c_void_p
    library.kvspaceXvalueInProcessAddress.argtypes = [ctypes.c_void_p]
    library.kvspaceAnchorOf.argtypes = (*path, ctypes.c_void_p)
    library.kvspaceMakeIndex.argtypes = path
    library.kvspaceRealloc.argtypes = (*path, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64))
    library.kvspaceResolveOffset.argtypes = (*path, ctypes.POINTER(ctypes.c_uint64))
    return library


class Target(ctypes.Structure):
    _fields_ = [("architecture", ctypes.c_char_p), ("path", ctypes.c_char_p), ("language", ctypes.c_char_p)]


class Runtime(ctypes.Structure):
    _fields_ = [
        ("kvspace", ctypes.c_void_p),
        ("pages", ctypes.c_void_p),
        ("active", ctypes.c_uint32),
        ("device_memory", ctypes.c_void_p),
    ]


class Anchor(ctypes.Structure):
    _fields_ = [
        ("node_offset", ctypes.c_uint64),
        ("epoch", ctypes.c_uint64),
        ("depth", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
    ]


text_strict = 4
header_size = 16
language = 1


class Definition:
    def __init__(self, space, library, name):
        self.space = space
        self.library = library
        self.anchor = ctypes.pointer(Anchor())
        key = name.encode()
        check(library.kvspaceAnchorOf(space, key, len(key), None, text_strict, self.anchor), key)

    def get(self, key):
        path = key.encode()
        offset = ctypes.c_uint64()
        check(
            self.library.kvspaceResolveOffset(
                self.space, path, len(path), self.anchor, text_strict, ctypes.byref(offset)
            ),
            key,
        )
        address = self.library.kvspaceXvalueInProcessAddress(self.space) + offset.value
        return ctypes.string_at(address + header_size, ctypes.c_uint64.from_address(address).value)

    def put(self, key, body, language_type="[]char/utf8"):
        path = key.encode()
        metadata = struct.pack("<BH", language, len(language_type)) + language_type.encode()
        offset = ctypes.c_uint64()
        check(
            self.library.kvspaceRealloc(
                self.space, path, len(path), self.anchor, text_strict, len(body), len(metadata), ctypes.byref(offset)
            ),
            key,
        )
        address = self.library.kvspaceXvalueInProcessAddress(self.space) + offset.value + header_size
        ctypes.memmove(address, body + metadata, len(body) + len(metadata))


def publish_operators(store, space, library, target, plan):
    import tilelang

    root = Path(tilelang.__file__).parent
    architecture = target.architecture.decode()
    declarations = []
    sources = {}
    for name, factory, dimensions, outputs, parameters in plan.implementations:
        python, cuda = lower_operator(name, factory, parameters, architecture.rsplit("/", 1)[-1])
        reads = list(map(array_type, dimensions))
        declarations.append(operation_source(f"{mlp_group}/_{name}", reads, list(map(array_type, outputs)), cuda, architecture))
        sources[name] = python
    register_cuda_sources(store, declarations)
    definitions = {}
    for name, python in sources.items():
        definition = Definition(space, library, f"/lib/{mlp_group}/_{name}/")
        directory = f".src/{architecture}/tilelang/".encode()
        check(library.kvspaceMakeIndex(space, directory, len(directory), definition.anchor, text_strict), directory)
        definition.put(f".src/{architecture}/tilelang/{name}.py", python)
        key = f".implementation/{architecture}/cuda/‥ctime"
        definitions[name] = definition, key, definition.get(key)
    subprocess.run(
        [project / "bin/rwkernelcuda", "publish", store, f"-I{root}/src", f"-I{root}/3rdparty/cutlass/include",
         *(f"--depends=/lib/{name}@{created}" for name, created in plan.dependencies),
         *(f"/lib/{mlp_group}/_{name}" for name in sources)],
        check=True,
    )
    return definitions


def verify(runtime, engine, definitions, dependencies, submit):
    import numpy
    import torch

    generator = numpy.random.default_rng(676)
    cases = generator.normal(size=(260, sum(map(math.prod, shapes))))
    cases[1:4] = 0
    cases[2, -1] = -0.25
    cases[3, 10:14] = [-2, 0, 3, 1]
    cases[3, 14:18] = [1, -1, 4, 2]
    layers = numpy.empty((len(cases), 9))
    retained = numpy.empty((len(cases), 5))
    reference = numpy.empty_like(layers)
    output = ctypes.c_double()

    def evaluate(row, function, intermediate=None, stale=False):
        results = intermediate.ctypes.data_as(ctypes.c_void_p) if intermediate is not None else ctypes.byref(output)
        count = len(intermediate) if intermediate is not None else 1
        identifier = ctypes.c_uint64()
        check(
            engine.createvthread(
                ctypes.byref(runtime),
                function,
                row.ctypes.data_as(ctypes.c_void_p),
                len(row),
                count,
                ctypes.byref(identifier),
            ),
            "createvthread",
        )
        check(engine.yieldvthread(ctypes.byref(runtime), identifier), "yieldvthread")
        status = 0
        try:
            lines = list(submit(identifier.value))
        except OSError as error:
            status = error.errno
        check(engine.claimvthread(ctypes.byref(runtime), identifier), "claimvthread")
        try:
            assert status == (errno.ESTALE if stale else 0), status
            if not stale:
                assert not lines, lines
                check(engine.readvthreadresults(ctypes.byref(runtime), identifier, results, count), "readvthreadresults")
        finally:
            check(engine.destroyvthread(ctypes.byref(runtime), identifier), "destroyvthread")

    entries = (b"evaluate", b"evaluate_partial", b"evaluate_entire")
    observations = numpy.empty((len(cases), len(entries)))
    for index, row in enumerate(cases):
        for column, entry in enumerate(entries):
            evaluate(row, entry)
            observations[index, column] = output.value
        inputs, hidden, bias, weights, offset = torch.from_numpy(row).split([2, 8, 4, 4, 1])
        linear_result = torch.nn.functional.linear(inputs, hidden.reshape(4, 2), bias)
        activation = torch.relu(linear_result)
        result = torch.nn.functional.linear(activation, weights.reshape(1, 4), offset)
        reference[index] = torch.cat((linear_result, activation, result)).numpy()
        evaluate(row, b"inspect_layers", layers[index, :8])
        evaluate(row, b"evaluate_saved", retained[index])
        layers[index, -1] = observations[index, 0]
    numpy.testing.assert_allclose(layers, reference, rtol=1e-12, atol=1e-12)
    print(
        "Explicit layer readback and prediction",
        len(cases),
        "passed, per-layer maximum errors",
        [
            numpy.max(numpy.abs(layers[:, section] - reference[:, section])).item()
            for section in (slice(4), slice(4, 8), slice(8, 9))
        ],
    )
    numpy.testing.assert_allclose(retained, reference[:, [8, 4, 5, 6, 7]], rtol=1e-12, atol=1e-12)
    print(f"evaluate_saved: {len(cases)} predictions and saved activations passed")
    expected = reference[:, -1]
    for entry, result in zip(entries, observations.T):
        numpy.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
        print(f"{entry.decode()}: {len(cases)} passed, max error vs PyTorch CPU={max(abs(result - expected)):.3g}")
    consumers = {"linear2x4": 0, "relu4": 0, "linear4x1": 0, "linear_relu2x4": 1,
                 "linear_relu_linear2x4x1": 2, "linear_relu_linear2x4x1_save": 3}
    entries += (b"evaluate_saved",)
    probes = [("_" + name, *record, consumers[name]) for name, record in definitions.items()]
    library = next(iter(definitions.values()))[0].library
    for name, timestamp in dependencies:
        source = Definition(runtime.kvspace, library, f"/lib/{name}/")
        probes.append((name, source, "‥ctime", struct.pack("<q", timestamp), 2))
    for name, definition, key, timestamp, column in probes:
        result = numpy.empty(5 if column == 3 else 1)
        definition.put(key, struct.pack("<q", time.time_ns()), "int64")
        try:
            evaluate(cases[0], entries[column], result, stale=True)
        finally:
            definition.put(key, timestamp, "int64")
        evaluate(cases[0], entries[column], result)
        numpy.testing.assert_array_equal(result, retained[0] if column == 3 else observations[0, column:column+1])
        print(f"{name}: stale code rejected, restored forward={result[0]}")


def verify_handoff(store, profiler):
    runner = project / "bin/kvlang"
    command = [runner, "run", store, "/lib/separate_handoff"]
    identifier = None
    for steps, expected in [
        (14, {"[CUDA memcpy HtoD]": 5}),
        (3, {"_linear2x4": 1}),
        (1, {"_relu4": 1}),
        (1, {"_linear4x1": 1}),
        (0, {"[CUDA memcpy DtoH]": 1}),
    ]:
        if steps:
            command.append(f"--pauseafterinstructions={steps}")
        if profiler:
            command = [profiler, "--csv", *command]
        process = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=60)
        if process.returncode:
            raise RuntimeError(process.stderr)
        current = re.search(r"^vid=(\d+)$", process.stderr, re.MULTILINE)[1]
        assert identifier is None or current == identifier
        identifier = current
        if profiler:
            rows = list(csv.reader(process.stderr.splitlines()))
            activities = {row[-1]: int(row[3]) for row in rows if row and row[0] == "GPU activities"}
            launches = sum(int(row[3]) for row in rows if row and row[-1] == "cudaLaunchKernel")
            assert activities == expected and launches == int(next(iter(expected)).startswith("_")), activities
            print(f"vid={identifier} {activities}")
        assert process.stdout.strip() == ("" if steps else "10.5")
        command = [runner, "resume", store, identifier]
    print(f"5 processes, vid={identifier}, forward=10.5")


@dataclass(frozen=True)
class DFlash2:
    directory: Path
    family = "dflash2"

    def validate(self):
        settings = json.loads((self.directory / "config.json").read_text())
        layers = settings["transformer_layer_config"]
        required = dict(
            architectures=["DFlash2DraftModel"],
            aux_hidden_state_layer_ids=[2, 10, 18, 26, 34],
            block_size=8,
            conv_group_size=16,
            conv_kernel_size=2,
            draft_vocab_size=151936,
            mask_token_id=151669,
            sample_from_anchor=False,
            selector_rank=256,
            selector_top_k=16,
            sliding_window_non_causal=True,
            speculators_model_type="dflash2",
        )
        shapes = dict(
            hidden_size=4096,
            intermediate_size=12288,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            attention_bias=False,
            num_hidden_layers=5,
            sliding_window=2048,
            layer_types=["sliding_attention"] * 5,
            rope_parameters={"rope_theta": 1000000, "rope_type": "default"},
        )
        if settings["speculators_config"]["verifier"]["name_or_path"] != "Qwen/Qwen3-8B":
            raise ValueError("DFlash2 requires the Qwen3-8B verifier")
        for configuration, expected in ((settings, required), (layers, shapes)):
            for name, value in expected.items():
                if configuration[name] != value:
                    raise ValueError(f"unsupported DFlash2 {name}")

    @property
    def parameters(self):
        def layers(*fields):
            return [(f"layers.{index}.{name}", shape) for index in range(5) for name, shape in fields]

        def convolutions(name, shape):
            return layers(*[(f"{module}_conv.{name}", shape) for module in ("attention", "mlp")])

        return dict(
            fusion=[("fc.weight", (4096, 20480))],
            scales=layers(("input_layernorm.weight", (4096,)), ("post_attention_layernorm.weight", (4096,)))
            + [("norm.weight", (4096,)), ("hidden_norm.weight", (4096,))],
            projection=layers(
                *[
                    (f"self_attn.{role}_proj.weight", (size, 4096))
                    for role, size in (("q", 4096), ("k", 1024), ("v", 1024))
                ]
            ),
            headscales=layers(("self_attn.q_norm.weight", (128,)), ("self_attn.k_norm.weight", (128,))),
            attention=layers(("self_attn.o_proj.weight", (4096, 4096))),
            expansion=layers(("mlp.gate_proj.weight", (12288, 4096)), ("mlp.up_proj.weight", (12288, 4096))),
            contraction=layers(("mlp.down_proj.weight", (4096, 12288))),
            coefficients=convolutions("kernel_projection.weight", (1024, 4096)),
            shifts=convolutions("base_kernel", (2, 2, 4096)),
            selection=[("candidate_selector.hidden_projection.weight", (256, 4096))],
            transitions=[(f"candidate_selector.{role}_codebook", (151936, 256)) for role in ("predecessor", "successor")],
        )

    @property
    def shapes(self):
        return dict(
            fusion=(4096, 20480),
            scales=(12, 4096),
            projection=(5, 6144, 4096),
            headscales=(5, 2, 128),
            attention=(5, 4096, 4096),
            expansion=(5, 2, 12288, 4096),
            contraction=(5, 4096, 12288),
            coefficients=(5, 2, 1024, 4096),
            shifts=(5, 2, 2, 2, 4096),
            selection=(256, 4096),
            transitions=(2, 151936, 256),
        )

    @property
    def types(self):
        return {name: "[" + ",".join(map(str, shape)) + "]uint16" for name, shape in self.shapes.items()}

    def element(self, role):
        return "uint16"


context_sizes = (512, 1024, 2048, 4096, 8192, 16384, 32768)
attention_tile = 512
prefix_page = 128


@dataclass(frozen=True)
class DecoderGeometry:
    family: str
    layers: int
    hidden: int
    intermediate: int
    heads: int
    key_heads: int
    width: int
    theta: int
    tied: bool
    stops: tuple
    yarn: tuple = ()
    vocabulary: int = 151936
    epsilon: float = 1e-6
    sharded: bool = False
    context: int = 512
    lanes: int = 1
    draft: Optional[DFlash2] = None

    @property
    def verification_rows(self):
        return 8 if self.draft else 4

    @property
    def uploads(self):
        roles = {role: self.types[role] for role in self.parameters}
        if self.draft:
            roles.update({"draft/" + name: kind for name, kind in self.draft.types.items()})
        return roles

    @property
    def supports_draft(self):
        return self.family == "qwen3" and self.hidden == 4096 and not self.yarn and self.lanes == 1

    def __post_init__(self):
        if self.draft and not self.supports_draft:
            raise ValueError("DFlash2 requires one Qwen3-8B session")
        if self.context not in context_sizes or self.lanes not in (1, 2, 4, 8):
            raise ValueError("invalid context or request count")
        if self.lanes * self.layers * 2 * self.context * self.keys * 4 >= 2**32:
            raise ValueError("attention cache exceeds the ndarray byte limit")

    def per_request(self, kind, *axes):
        dimensions = ((self.lanes,) if self.lanes > 1 else ()) + axes
        return "[" + ",".join(map(str, dimensions)) + "]" + kind

    @property
    def partition_attention(self):
        return self.lanes == 1 and self.context >= 2048

    @property
    def partial_scores(self):
        return f"[{self.heads},{self.context // attention_tile},{self.width + 2}]float32"

    @property
    def representations(self):
        return f"[{self.context},{self.hidden}]float32"

    @property
    def sequence(self):
        return self.per_request("int64", self.context)

    @property
    def position(self):
        return "int64" if self.lanes == 1 else "[32,2]int64"

    @property
    def page_table(self):
        return f"[{self.lanes},{self.context // prefix_page}]uint8"

    @property
    def progress(self):
        return f"[{self.lanes},5]int64"

    @property
    def requests(self):
        return f"[{self.lanes},3]int64"

    @property
    def scores(self):
        return self.per_request("float32", self.vocabulary)

    @property
    def rotation(self):
        frequencies = [self.theta ** (-2 * index / self.width) for index in range(self.width // 2)]
        if self.family == "llama":
            for index, frequency in enumerate(frequencies):
                blend = min(1, max(0, (8192 * frequency / math.tau - 1) / 3))
                frequencies[index] = frequency * (blend + (1 - blend) / 8)
        if not self.yarn:
            return frequencies, 1.0
        factor, positions, attention = self.yarn

        def cutoff(turns):
            return self.width * math.log(positions / (math.tau * turns)) / (2 * math.log(self.theta))

        begin = math.floor(cutoff(32))
        end = math.ceil(cutoff(1))
        for index, frequency in enumerate(frequencies):
            fraction = min(1, max(0, (index - begin) / (end - begin)))
            frequencies[index] = frequency * (1 - fraction + fraction / factor)
        return frequencies, attention * (1 + 0.1 * math.log(factor))

    @property
    def loader(self):
        if self.yarn:
            return "deepseek_r1_0528_qwen3"
        if self.family == "qwen3" and self.theta == 5000000:
            return "qwen3_instruct_2507"
        return self.family

    @property
    def keys(self):
        return self.key_heads * self.width

    @property
    def queries(self):
        return self.heads * self.width

    @property
    def projection(self):
        return self.queries + 2 * self.keys

    @property
    def cache(self):
        return self.per_request("float32", self.layers, 2, self.context, self.key_heads, self.width)

    @property
    def quantized(self):
        return self.family == "qwen3" or self.sharded

    @property
    def sort_blocks(self):
        return (self.vocabulary + 1023) // 1024

    @property
    def scan_blocks(self):
        return (self.vocabulary + 255) // 256

    @property
    def shapes(self):
        def matrix(rows, columns):
            return (rows, columns // 32, 34) if self.quantized else (rows, columns)

        expansion = (self.layers, *matrix(self.intermediate, self.hidden))
        shapes = dict(
            embedding=matrix(self.vocabulary, self.hidden),
            scales=(2 * self.layers + 1, self.hidden),
            projection=(self.layers, *matrix(self.projection, self.hidden)),
            attention=(self.layers, *matrix(self.hidden, self.queries)),
            expansion=expansion if self.quantized else (self.layers, 2, self.intermediate, self.hidden),
            contraction=(self.layers, *matrix(self.hidden, self.intermediate)),
            classifier=matrix(self.vocabulary, self.hidden),
        )
        if self.quantized:
            shapes["gate"] = expansion
        if self.family == "qwen2":
            shapes["bias"] = (self.layers, self.projection)
        if self.family == "qwen3":
            shapes["headscales"] = (self.layers, 2, self.width)
        return shapes

    def element(self, role):
        if self.quantized:
            return "float32" if role in ("scales", "headscales", "bias") else "uint8"
        return "uint16"

    @property
    def types(self):
        return {name: "[" + ",".join(map(str, shape)) + "]" + self.element(name) for name, shape in self.shapes.items()}

    @property
    def parameters(self):
        if self.family == "qwen3":

            def blocks(*fields):
                return [(f"blk.{layer}.{name}.weight", shape) for layer in range(self.layers) for name, shape in fields]

            scale = (self.hidden,)
            head = (self.width,)
            embedding = (self.vocabulary, self.hidden)
            expansion = (self.intermediate, self.hidden)
            tensors = dict(
                embedding=[("token_embd.weight", embedding)],
                scales=blocks(("attn_norm", scale), ("ffn_norm", scale)) + [("output_norm.weight", scale)],
                projection=blocks(
                    ("attn_q", (self.queries, self.hidden)),
                    ("attn_k", (self.keys, self.hidden)),
                    ("attn_v", (self.keys, self.hidden)),
                ),
                headscales=blocks(("attn_q_norm", head), ("attn_k_norm", head)),
                attention=blocks(("attn_output", (self.hidden, self.queries))),
                gate=blocks(("ffn_gate", expansion)),
                expansion=blocks(("ffn_up", expansion)),
                contraction=blocks(("ffn_down", (self.hidden, self.intermediate))),
            )
            if not self.tied:
                tensors["classifier"] = [("output.weight", embedding)]
            return tensors

        def stack(*names):
            return [(f"model.layers.{layer}.{name}", shape) for layer in range(self.layers) for name, shape in names]

        vector = (self.hidden,)
        embedding = (self.vocabulary, self.hidden)
        tensors = dict(
            embedding=[("model.embed_tokens.weight", embedding)],
            scales=stack(("input_layernorm.weight", vector), ("post_attention_layernorm.weight", vector))
            + [("model.norm.weight", vector)],
            projection=stack(
                *[
                    (f"self_attn.{name}_proj.weight", (size, self.hidden))
                    for name, size in (("q", self.queries), ("k", self.keys), ("v", self.keys))
                ]
            ),
            attention=stack(("self_attn.o_proj.weight", (self.hidden, self.queries))),
            contraction=stack(("mlp.down_proj.weight", (self.hidden, self.intermediate))),
        )
        if self.family == "qwen2":
            tensors["bias"] = stack(
                *[
                    (f"self_attn.{name}_proj.bias", (size,))
                    for name, size in (("q", self.queries), ("k", self.keys), ("v", self.keys))
                ]
            )
        gate = ("mlp.gate_proj.weight", (self.intermediate, self.hidden))
        expansion = ("mlp.up_proj.weight", (self.intermediate, self.hidden))
        if self.quantized:
            tensors["gate"] = stack(gate)
            tensors["expansion"] = stack(expansion)
        else:
            tensors["expansion"] = stack(gate, expansion)
        if not self.tied:
            tensors["classifier"] = [("lm_head.weight", embedding)]
        return tensors

    def bindings(self):
        return ["/weights/"]

    @property
    def activations(self):
        return dict(
            hidden=f"[32,{self.hidden}]float32",
            normalized=f"[32,{self.hidden}]float32",
            projected=f"[32,{self.projection}]float32",
            query=f"[32,{self.heads},{self.width}]float32",
            context=f"[32,{self.queries}]float32",
            residual=f"[32,{self.hidden}]float32",
            product=f"[32,{self.intermediate}]float32",
            output=self.per_request("float32", self.hidden),
        )

    @property
    def inference(self):
        return "deepx/infer" if self.lanes == 1 else "deepx/infer/batch"

    def published(self, handle):
        from tutorial.cuda import test

        def parameter_type(function, column):
            declaration = test.Definition(handle, function).read(f".param/@[2]int32:0,{column}".encode())
            return declaration[1 : declaration.index(0, 1)].decode()

        cache = parameter_type(f"deepx/model/{self.family}/forward", 1)
        shape = list(map(int, cache[1 : cache.index("]")].split(",")))
        geometry = replace(self, context=shape[-3], lanes=shape[0] if len(shape) == 6 else 1)
        if geometry.cache != cache or geometry.types["embedding"] != parameter_type("deepx/_transform/_embedding", -1):
            raise ValueError("published model does not match this configuration")
        return geometry

    def specialize(self):
        model = deepx / "model" / self.family
        loader = (model / "loader.kv").read_text()
        forward = (model / "forward.kv").read_text()
        reference = samples[self.family]
        forward = forward.replace(reference.cache, self.cache).replace(reference.sequence, self.sequence)
        forward = forward.replace(reference.scores, self.scores)
        forward = forward.replace(f"*rows, {reference.layers})", f"*rows, {self.layers})")

        declaration, fields = loader.split("    def Weights/ {\n")
        fields, upload = fields.split("    }\n", 1)
        roles = re.findall(r"(?m)^        (\w+):", fields)
        if roles != list(reference.parameters):
            raise ValueError(f"weight roles in {model} differ from its layout")
        roles = list(self.parameters)
        fields = "".join(f"        {name}:{self.types[name]}\n" for name in roles)
        if self.quantized and not reference.quantized:
            upload = upload.replace("        (*weights)/expansion = cuda/_h2d((*source)/expansion)", "        (*weights)/gate = cuda/_h2d((*source)/gate)\n        (*weights)/expansion = cuda/_h2d((*source)/expansion)")
        if reference.tied and not self.tied:
            upload = upload.replace("\n    }\n}", "\n        (*weights)/classifier = cuda/_h2d((*source)/classifier)\n    }\n}")
        loader = declaration + "    def Weights/ {\n" + fields + "    }\n" + upload

        attention, feed, transformer = [(deepx / name).read_text() for name in ("attention.kv", "feedforward.kv", "transformer.kv")]
        if self.quantized:
            feed = feed.replace("_silu_product((*weights)/expansion,", "_silu_product((*weights)/gate, (*weights)/expansion,")
        if self.partition_attention:
            attention = attention.replace("    def attention/ {", "    def attention/ {\n        partial:" + self.partial_scores)
            direct = "(*state)/attention/context = deepx/_attend/_attention((*state)/attention/query, *cache, *layer, *position, *rows)"
            attention = attention.replace(direct, f"""if (*rows == 1 && *position >= 1024) {{
            (*state)/attention/partial = deepx/_attend/_partition_attention((*state)/attention/query, *cache, *layer, *position)
            (*state)/attention/context = deepx/_attend/_merge_attention((*state)/attention/partial, *position)
        }} else {{
            {direct}
        }}""")
        source = "\n".join((attention, feed, transformer, forward))
        source = source.replace("[.,2,.,.,.]float32", self.cache).replace("[.]int64", self.sequence)
        source = re.sub(r"(\w+):\[[\d,.]*\.[\d,.]*\]float32", lambda m: m[1] + ":" + self.activations[m[1]], source)
        positions = f"*{self.position} #position, *int64 #rows"
        routing = ""
        if self.lanes > 1:
            positions += f", *{self.page_table} #pages"
            routing = ", *pages"
            source = source.replace("deepx/attend(*weights/, layer, *position, *rows)", "deepx/attend(*weights/, layer, *position, *rows, *pages)")
            source = source.replace("*layer, *position, *rows)", "*layer, *position, *rows, *pages)")
        if self.draft:
            positions += ", *bool #collect"
            routing = ", *collect"
            loader = loader.replace("    def Weights/ {", "    def Weights/ {\n        draft/:deepx/model/dflash2/Weights/")
            loader = loader.replace("\n    }\n}", "\n        (*weights)/draft/ = deepx/model/dflash2/upload((*source)/draft/)\n    }\n}")
            source = source.replace("    def transformer/ {", "    def transformer/ {\n        features:[32,20480]float32\n        draft/:deepx/model/dflash2/Buffers/")
            source = source.replace("            *cache, *state/ = deepx/attend(", """            if (*collect && layer % 8 == 2) {
                (*state)/features = deepx/_transform/_capture((*state)/hidden, layer, *rows)
            }
            *cache, *state/ = deepx/attend(""")
            source = source.replace("        if (!isnullptr(scores))", """        if (*collect) {
            (*state)/draft/ = deepx/model/dflash2/update((*weights)/draft/, (*state)/features, *position, *rows)
        }
        if (!isnullptr(scores))""")
        source = source.replace("*int64 #position, *int64 #rows", positions)
        if self.draft:
            source = source.replace("*int64 #layer, " + positions, "*int64 #layer, *int64 #position, *int64 #rows")
        source = source.replace(f"*rows, {self.layers})", f"*rows{routing}, {self.layers})")
        driver = self.inference_source()
        if not self.tied:
            source = source.replace("_scores((*weights)/embedding,", "_scores((*weights)/classifier,")
            driver = driver.replace("_scores((*weights)/embedding,", "_scores((*weights)/classifier,")
        files = [loader, source, driver]
        if self.draft:
            companion = deepx / "model/dflash2"
            files[:0] = [(companion / name).read_text().replace(",512,8,128]", f",{self.context},8,128]").replace("[512]int64", self.sequence)
                         for name in ("loader.kv", "forward.kv")]
        return re.sub(r"deepx/model/(?=project\(|forward\(|Weights/|_forward/)", f"deepx/model/{self.family}/",
                      "\n".join(files))

    def inference_declarations(self):
        yield f"context_capacity:int64 = {self.context}"
        yield f"vocabulary_size:int64 = {self.vocabulary}"
        operations = decoder_operations(self)
        names = ("initialize", "prefix", "scores", "rank", "probabilities")
        if self.lanes > 1:
            yield f"lane_count:int64 = {self.lanes}"
            yield self.requests
        else:
            yield f"verification_rows:int64 = {self.verification_rows}"
            names += ("final_norm", "verify_norm", "verify_scores", "verify_rank", "verify_probabilities", "verify_greedy")
        for name in names:
            for output in operations[name].writes:
                yield output.split()[-1]

    def inference_source(self):
        folder = deepx / "infer"
        parts = ["batch.kv"] if self.lanes > 1 else ["session.kv", "generate.kv"]
        program = "\n".join((folder / path).read_text() for path in parts)
        reference = replace(samples["qwen2"], lanes=4 if self.lanes > 1 else 1)
        declarations = dict(zip(reference.inference_declarations(), self.inference_declarations()))
        pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, declarations)) + r")(?!\w)"
        program = re.sub(pattern, lambda match: declarations[match[0]], program)
        program = program.replace("token == 151645 || token == 151643", " || ".join(f"token == {token}" for token in self.stops))
        if self.draft:
            program = attach_draft(program)
        return (folder / "sampling.kv").read_text() + "\n" + program


samples = {
    "qwen2": DecoderGeometry("qwen2", 24, 896, 4864, 14, 2, 64, 1000000, True, (151645, 151643)),
    "qwen3": DecoderGeometry("qwen3", 28, 1024, 3072, 16, 8, 128, 1000000, True, (151645, 151643)),
    "qwen2-7b": DecoderGeometry(
        "qwen2", 28, 3584, 18944, 28, 4, 128, 10000, False, (151643,), vocabulary=152064, sharded=True
    ),
    "llama": DecoderGeometry(
        "llama", 32, 4096, 14336, 32, 8, 128, 500000, False, (128001,), vocabulary=128256, epsilon=1e-5, sharded=True
    ),
}
supported_shapes = (
    *samples.values(),
    DecoderGeometry("qwen2", 28, 1536, 8960, 12, 2, 128, 10000, False, (151643,)),
    DecoderGeometry("qwen3", 36, 2560, 9728, 32, 8, 128, 5000000, True, (151645, 151643)),
    DecoderGeometry("qwen3", 36, 4096, 12288, 32, 8, 128, 1000000, False, (151645, 151643)),
    DecoderGeometry("qwen3", 36, 4096, 12288, 32, 8, 128, 1000000, False, (151645,), (4.0, 32768, 0.8782488562869419)),
)


def geometry_for(directory):
    settings = json.loads((directory / "config.json").read_text())
    family = settings["model_type"]
    if family not in samples:
        raise ValueError(f"unsupported architecture {family}")
    expected = dict(hidden_act="silu")
    if family != "llama":
        expected["use_sliding_window"] = False
    if family != "qwen2":
        expected["attention_bias"] = False
    yarn = ()
    scaling = settings.get("rope_scaling")
    if family == "llama":
        expected.update(
            mlp_bias=False,
            rope_scaling=dict(
                factor=8, low_freq_factor=1, high_freq_factor=4, original_max_position_embeddings=8192, rope_type="llama3"
            ),
        )
    elif scaling is not None:
        if scaling["rope_type"] != "yarn":
            raise ValueError("expected YaRN scaling")
        yarn = scaling["factor"], scaling["original_max_position_embeddings"], scaling["attn_factor"]
    for setting, value in expected.items():
        if settings[setting] != value:
            raise ValueError(f"{family} requires {setting}={value}")
    generation = directory / "generation_config.json"
    stops = json.loads(generation.read_text())["eos_token_id"] if generation.is_file() else settings["eos_token_id"]
    heads = settings["num_attention_heads"]
    width = settings["head_dim"] if family == "qwen3" else settings["hidden_size"] // heads
    model_shape = DecoderGeometry(
        family,
        settings["num_hidden_layers"],
        settings["hidden_size"],
        settings["intermediate_size"],
        heads,
        settings["num_key_value_heads"],
        width,
        settings["rope_theta"],
        settings["tie_word_embeddings"],
        tuple(stops) if isinstance(stops, list) else (stops,),
        yarn,
        settings["vocab_size"],
        settings["rms_norm_eps"],
        (directory / "model.safetensors.index.json").is_file(),
    )
    if model_shape not in supported_shapes:
        raise ValueError(f"unsupported model configuration {model_shape}")
    return model_shape


def gguf_fields(model):
    return {
        "general.architecture": model.family,
        "qwen3.block_count": model.layers,
        "qwen3.embedding_length": model.hidden,
        "qwen3.feed_forward_length": model.intermediate,
        "qwen3.attention.head_count": model.heads,
        "qwen3.attention.head_count_kv": model.key_heads,
        "qwen3.attention.key_length": model.width,
        "qwen3.rope.freq_base": model.theta,
    }


published_shards = {
    "DeepSeek-R1-Distill-Llama-8B": (
        "7e6b24744354ef4ba547547cc758339090f46ba2da917845cfc69f7d4ded9edb",
        "19fb83b79bd0d06d49b7cf6f86b83f5183cd292aa2c028d633ca4fceac1ae742",
    ),
    "DeepSeek-R1-Distill-Qwen-7B": (
        "8b27be8d43b81d0cd19b3113ef88caf1a61c2fc602de77e3cce97aedcec184b4",
        "1780a9502f56f592cb4d6262c8c76ca8ad36a86b0257e052c672d87f49707e80",
    ),
}


def verify_shards(directory, filenames):
    import hashlib

    expected = published_shards.get(directory.name)
    if expected is None:
        return
    if len(expected) != len(filenames):
        raise ValueError(f"expected {len(expected)} weight shards in {directory}")
    for name, checksum in zip(filenames, expected):
        digest = hashlib.sha256()
        with (directory / name).open("rb") as stream:
            while block := stream.read(8 << 20):
                digest.update(block)
        if digest.hexdigest() != checksum:
            raise ValueError(f"{directory / name} SHA-256 {digest.hexdigest()} differs from {checksum}")


def checkpoint_files(directory, geometry, names):
    if geometry.family == "qwen3":
        (path,) = directory.glob("*Q8_0.gguf")
        return [(path, names)]
    index = directory / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.is_file() else dict.fromkeys(names, "model.safetensors")
    if mapping.keys() != names:
        raise ValueError(f"unexpected tensor names in {directory}")
    filenames = sorted(set(mapping.values()))
    for filename in filenames:
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"invalid tensor shard {filename}")
    verify_shards(directory, filenames)
    return [(directory / filename, {name for name in names if mapping[name] == filename}) for filename in filenames]


def reference_locations(path):
    if path.suffix == ".gguf":
        import gguf

        for tensor in gguf.GGUFReader(path).tensors:
            yield tensor.name, (tensor.tensor_type.name, tuple(tensor.shape[::-1]), tensor.data_offset, tensor.n_bytes)
        return

    from safetensors import safe_open

    with path.open("rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        entries = json.loads(file.read(length))
    with safe_open(path, framework="numpy") as reader:
        for name in reader.keys():
            tensor = reader.get_slice(name)
            begin, end = entries[name]["data_offsets"]
            yield name, (tensor.get_dtype(), tuple(tensor.get_shape()), length + 8 + begin, end - begin)


def verify_weights(library, directory):
    import numpy as np
    from tutorial.cuda import test

    models = [(library.geometry, directory)]
    if library.geometry.draft:
        models.append((library.geometry.draft, library.geometry.draft.directory))
    with test.execution_channel(library.connection) as submit:
        loader = replace(library, submit=submit)
        for geometry, source in models:
            arrays = checkpoint_arrays(loader, source, geometry, verify=True)
            print(f"{source.name}: verified {len(arrays)} tensor names, types, shapes and file ranges")
            if geometry.family in ("qwen2", "llama"):
                import gguf

                name = geometry.parameters["embedding"][0][0]
                words = arrays[name][: 1 << 23]
                result = np.empty(words.size // 32 * 34, dtype=np.uint8)
                count = quantize(loader, geometry.family, words, result)
                values = (words.astype(np.uint32) << 16).view(np.float32).reshape(-1, 32)
                scale = np.max(np.abs(values), axis=1) / 127
                values[scale.astype(np.float16) == 0] = 0
                np.testing.assert_array_equal(result[:count], gguf.quants.Q8_0.quantize_blocks(values).reshape(-1))
                print(f"{name}: verified {count} Q8_0 bytes")
            drop_session(library.handle, "/loading/")


def checkpoint_arrays(library, directory, geometry, verify=False):
    import numpy as np
    from tutorial.cuda import test

    expected = {}
    for role, plan in geometry.parameters.items():
        datatype = "BF16"
        if geometry.family == "qwen3":
            datatype = "Q8_0" if geometry.element(role) == "uint8" else "F32"
        for name, shape in plan:
            expected[name] = datatype, shape

    arrays = {}
    for path, names in checkpoint_files(directory, geometry, expected.keys()):
        encoded = os.fsencode(path)
        allocate(library.handle, "/loading/path", "[]char/utf8", np.uint8, len(encoded))[:] = np.frombuffer(encoded, np.uint8)
        writes = ["/loading/tensors/"]
        if geometry.family == "qwen3":
            writes.append("/loading/metadata/")
        start(library, f"deepx/model/{geometry.family}/locate", ["/loading/path"], writes)
        if geometry.family == "qwen3":
            metadata = Definition(library.handle, test.space, "/loading/metadata/")
            for key, value in gguf_fields(geometry).items():
                element = "<f" if key.endswith("freq_base") else "<I"
                data = metadata.get(key)
                actual = data.decode() if isinstance(value, str) else struct.unpack(element, data)[0]
                if actual != value:
                    raise ValueError(f"GGUF disagrees with model configuration at {key}")
        if set(members(library, "/loading/tensors/")) != {name + "/" for name in names}:
            raise ValueError(f"index differs from {path}")
        reference = dict(reference_locations(path)) if verify else None
        file = np.memmap(path, mode="r", dtype=np.uint8)
        for name in names:
            record = Definition(library.handle, test.space, f"/loading/tensors/{name}/")
            datatype = record.get("dtype").decode()
            shape = tuple(np.frombuffer(record.get("shape"), dtype="<i8"))
            if (datatype, shape) != expected[name]:
                raise ValueError(f"unexpected dtype or shape for {name}: {datatype} {shape}")
            offset = int.from_bytes(record.get("offset"), "little")
            size = int.from_bytes(record.get("length"), "little")
            if verify and reference[name] != (datatype, shape, offset, size):
                raise ValueError(f"{path}: incorrect tensor descriptor for {name}")
            arrays[name] = file[offset : offset + size].view({"BF16": "<u2", "Q8_0": "u1", "F32": "<f4"}[datatype])
    return arrays


def quantize(library, family, words, destination):
    import numpy as np
    from tutorial.cuda import test

    position = 0
    for begin in range(0, words.size, 1 << 23):
        chunk = words[begin : begin + (1 << 23)]
        allocate(library.handle, "/loading/values", f"[{chunk.size}]uint16", np.uint16, chunk.size)[:] = chunk
        start(library, f"deepx/model/{family}/quantize", ["/loading/values"], ["/loading/blocks"])
        key = b"/loading/blocks"
        address = test.address_of(library.handle, key, len(key), None, test.text_strict)
        length = ctypes.c_uint64.from_address(address).value
        destination[position : position + length] = np.ctypeslib.as_array(
            (ctypes.c_uint8 * length).from_address(address + test.header_size)
        )
        position += length
    return position


def pack_model(library, directory, geometry, prefix):
    import numpy as np

    arrays = checkpoint_arrays(library, directory, geometry)
    allocate(library.handle, prefix, f"/lib/deepx/model/{geometry.family}/Weights/", np.uint8, 0)
    total = 0
    for role, plan in geometry.parameters.items():
        kind = geometry.element(role)
        buffer = allocate(library.handle, prefix + role, geometry.types[role], kind, math.prod(geometry.shapes[role]))
        position = 0
        for name, _ in plan:
            values = arrays[name]
            if values.dtype == np.uint16 and kind == "uint8":
                position += quantize(library, geometry.family, values, buffer[position:])
            else:
                if values.dtype == np.uint16 and kind == "float32":
                    values = (values.astype(np.uint32) << 16).view(np.float32)
                buffer[position : position + values.size] = values
                position += values.size
        if position != buffer.size:
            raise ValueError(f"{role}: packed {position} elements, expected {buffer.size}")
        total += buffer.nbytes
    print("packed", len(arrays), "tensors in", len(geometry.parameters), "keys,", total, "bytes", flush=True)


def pack_weights(library, directory):
    from tutorial.cuda import test

    geometry = library.geometry
    with test.execution_channel(library.connection) as submit:
        loader = replace(library, submit=submit)
        try:
            pack_model(loader, directory, geometry, "/source/")
            if geometry.draft:
                pack_model(loader, geometry.draft.directory, geometry.draft, "/source/draft/")
        finally:
            drop_session(library.handle, "/loading/")


def allocate(handle, key, datatype, dtype, elements):
    import numpy as np
    from tutorial.cuda import test

    path = key.encode()
    language_type = datatype.encode()
    attributes = struct.pack("<BH", test.language_type, len(language_type)) + language_type
    offset = test.length()
    size = np.dtype(dtype).itemsize * elements
    check(
        test.space.kvspaceRealloc(
            handle, path, len(path), None, test.text_strict, size, len(attributes), ctypes.byref(offset)
        ),
        key,
    )
    body = test.space.kvspaceXvalueInProcessAddress(handle) + offset.value + test.header_size
    ctypes.memmove(body + size, attributes, len(attributes))
    return np.frombuffer((ctypes.c_uint8 * size).from_address(body), dtype=dtype)


@dataclass(frozen=True)
class CudaOperation:
    function: str
    reads: list
    writes: list
    blocks: int
    threads: int

    def path(self, operator):
        return f"{rwkernel_group(self.function)}/_{operator}"

    def implementation(self, name, source):
        return operation_source(self.path(name), self.reads, self.writes, source)


def decoder_operations(geometry):
    model = f"deepx/model/{geometry.family}"
    inference = geometry.inference
    sampling = f"{inference}/advance" if geometry.lanes > 1 else f"{inference}/generate"
    weights, cache = geometry.types, geometry.cache
    tokens, position, lanes = geometry.sequence, geometry.position, geometry.lanes
    arrays = geometry.activations
    hidden = arrays["hidden"]
    projected = arrays["projected"]
    query = arrays["query"]
    product = arrays["product"]
    scores = geometry.scores
    integer = "int64"
    layer = [integer, integer]
    context = arrays["context"]
    projection = [weights["projection"]]
    rotary = []
    expansion = [weights["expansion"]]
    if "headscales" in weights:
        rotary.append(weights["headscales"])
    if "gate" in weights:
        expansion.insert(0, weights["gate"])
    if "bias" in weights:
        projection.append(weights["bias"])
    def active(value):
        return "r " + value if lanes > 1 else value

    routing = ["r " + geometry.page_table] if lanes > 1 else []
    blocks = geometry.layers * 2 * geometry.context * geometry.keys * lanes // 128
    representations = geometry.representations
    operations = {"initialize": CudaOperation(f"{inference}/initialize", [], [cache, representations] if lanes == 1 else [cache], blocks, 128)}
    if lanes == 1:
        operations["fork"] = CudaOperation("deepx/infer/fork", ["r " + cache, integer, "r " + representations], [cache, representations], blocks, 128)
        operations["remember"] = CudaOperation("deepx/infer/prefill", ["r " + hidden, integer, integer], ["rw " + representations], geometry.hidden // 4, 128)
        operations["prefix"] = CudaOperation("deepx/infer/prefill", ["r []int64"], [tokens], geometry.context // 512, 512)
    else:
        operations["empty"] = CudaOperation("deepx/infer/batch/open_schedule", [], [tokens, geometry.progress, geometry.page_table], lanes * geometry.context // 512, 512)
        operations["prefix"] = CudaOperation("deepx/infer/batch/admit",
            ["r []int64", geometry.requests, integer, integer],
            ["rw " + tokens, "Rw " + geometry.progress, "rW " + geometry.page_table, f"[{lanes}]int64"],
            1,
            256,
        )
        operations["schedule"] = CudaOperation(sampling, [integer], ["Rw " + geometry.progress, position], 1, 1)
    operations.update(
        {
            "embedding": CudaOperation("deepx/transform", [active(weights["embedding"]), active(tokens), position, integer], [hidden], geometry.hidden // 4, 128),
            "attention_norm": CudaOperation("deepx/attend", [weights["scales"]] + layer + [hidden], [hidden], 32, 128),
            "project": CudaOperation(f"{model}/project", projection + layer + [hidden], [projected], geometry.projection // 4, 128),
            "rotary": CudaOperation(f"{model}/project",
                [*map(active, rotary), active(projected), integer, active(position), integer] + routing,
                ["w " + query, "rw " + cache],
                (geometry.queries + geometry.keys) // 4,
                128,
            ),
            "attention": CudaOperation("deepx/attend", [active(query), active(cache), integer, position, integer] + routing, [context], 32 * geometry.heads, 128),
            "attention_residual": CudaOperation("deepx/attend",
                [weights["attention"]] + layer + [context, hidden],
                [hidden],
                geometry.hidden // 4,
                128,
            ),
            "feedforward_norm": CudaOperation("deepx/feed_forward", [weights["scales"]] + layer + [hidden], [hidden], 32, 128),
            "silu_product": CudaOperation("deepx/feed_forward", expansion + layer + [hidden], [product], geometry.intermediate // 4, 128),
            "feedforward_residual": CudaOperation("deepx/feed_forward",
                [weights["contraction"]] + layer + [product, hidden],
                [hidden],
                geometry.hidden // 4,
                128,
            ),
            "final_norm": CudaOperation(f"{model}/forward",
                [weights["scales"], integer, "[+]float32" if lanes == 1 else hidden],
                [arrays["output"]],
                lanes,
                128,
            ),
            "scores": CudaOperation(f"{model}/forward", [weights["classifier"], arrays["output"]], [scores], geometry.vocabulary // 4, 128),
            "greedy": CudaOperation(sampling,
                [scores, integer] if lanes == 1 else [active(scores)],
                ["rw " + tokens, f"[{lanes}]int64"]
                + (["Rw " + position, "rw " + geometry.progress] if lanes > 1 else []),
                lanes,
                256,
            ),
        }
    )
    if geometry.partition_attention:
        operations["partition_attention"] = CudaOperation("deepx/attend",
            [query, cache, integer, position],
            [geometry.partial_scores],
            geometry.context // attention_tile * geometry.heads,
            128,
        )
        operations["merge_attention"] = CudaOperation("deepx/attend", [geometry.partial_scores, position], [context], geometry.heads, geometry.width)
    rows = geometry.verification_rows
    candidates = f"[{rows},{geometry.vocabulary}]float32"
    selections = operations["greedy"].writes
    modes = ((1, ""), (rows, "verify_")) if lanes == 1 else ((lanes, ""),)
    for count, prefix in modes:
        shape = f"{count}," if count > 1 else ""
        order = f"[{shape}{geometry.vocabulary}]uint64"
        logits = candidates if prefix else scores
        cumulative = f"[{shape}{geometry.scan_blocks * 256}]float64"
        if lanes == 1:
            probabilities = [integer, "float64", "float64"]
            sample = [integer, "float64", "[]float64", integer] + ([] if prefix else [integer])
        else:
            probabilities = ["r []int64", "r []float64", geometry.progress]
            sample = ["r []int64", "r []float64", "r []float64"]
        operations.update(
            {
                prefix + "rank": CudaOperation(sampling, [logits], [order], geometry.sort_blocks * count, 256),
                prefix + "merge": CudaOperation(sampling, [order, integer, integer], [order], geometry.scan_blocks * count, 256),
                prefix + "probabilities": CudaOperation(sampling,
                    ["r " + logits, "r " + order, *probabilities],
                    ["w " + cumulative if lanes > 1 else cumulative],
                    geometry.scan_blocks * count,
                    256,
                ),
                prefix + "sample": CudaOperation(sampling,
                    [active(order), active(cumulative), *sample],
                    [f"[{count}]int64"] if prefix else selections,
                    count,
                    1024,
                ),
            }
        )
    if lanes > 1:
        operations.update(
            {
                "penalize": CudaOperation(sampling, ["r []float64", active(geometry.progress), position, active(tokens)], ["rw " + scores], lanes, 512),
                "constrain": CudaOperation(sampling,
                    ["r []int64", "r []int64", geometry.progress],
                    ["rw " + scores],
                    geometry.scan_blocks * lanes,
                    256,
                ),
                "transition": CudaOperation(sampling, ["r []int64", "r []int64", f"[{lanes}]int64"], ["rw " + geometry.progress], lanes, 1),
            }
        )
    else:
        normalized = f"[{rows},{geometry.hidden}]float32"
        penalties = ["float64", integer, "r " + tokens, integer, "float64", "float64"]
        operations.update(
            {
                "penalize": CudaOperation(sampling, penalties, ["rw " + scores], 1, 512),
                "constrain": CudaOperation(sampling, ["[]int64", integer, integer], ["rw " + scores], geometry.scan_blocks, 256),
                "verify_constrain": CudaOperation("deepx/infer/generate",
                    ["[]int64", integer, integer, tokens, integer],
                    ["rw " + candidates],
                    geometry.scan_blocks * rows,
                    256,
                ),
                "verify_norm": CudaOperation("deepx/infer/generate", [weights["scales"], representations, integer], [normalized], rows, 128),
                "verify_scores": CudaOperation("deepx/infer/generate", [weights["classifier"], normalized], [candidates], geometry.vocabulary // 4, 128),
                "verify_penalize": CudaOperation("deepx/infer/generate", penalties, ["rw " + candidates], rows, 512),
                "verify_greedy": CudaOperation("deepx/infer/generate", [candidates], [f"[{rows}]int64"], rows, 256),
                "accept": CudaOperation("deepx/infer/generate", [f"[{rows}]int64", integer], ["rw " + tokens, f"[{rows}]int64"], 1, 1),
                "repeat": CudaOperation("deepx/infer/generate", [integer, integer], ["RW " + tokens], 1, 1),
            }
        )
    return operations


def operation_source(name, reads, writes, source, architecture="gpu/nvidia"):
    def signature(types, direction):
        default = "R" if direction == "input" else "W"
        return ", ".join(f"{kind if ' ' in kind else default + ' ' + kind} #{direction}{index}" for index, kind in enumerate(types))

    declaration = f'// def {name}({signature(reads, "input")}) -> ({signature(writes, "output")}) on {architecture}'
    return name, f"{declaration}\n{source}"


def register_cuda_sources(store, implementations, report=None):
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for name, source in implementations:
            path = Path(directory) / f"{name}.cu"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as output:
                output.write(source)
            paths.append(path)
        subprocess.run([project / "bin/rwkernellayout", store, "nvcc", *paths], check=True, stderr=report)


def draft_operations(geometry):
    weights = geometry.draft.types
    hidden = "[32,4096]float32"
    features = "[32,20480]float32"
    cache = f"[5,2,{geometry.context},8,128]float32"
    projected = "[32,6144]float32"
    query = "[32,32,128]float32"
    coefficients = "[8,2,2,256]float32"
    update = "[8,4096]float32"
    product = "[8,12288]float32"
    selection = "[8,256]float32"
    scores = "[8,151936]float32"
    shortlist = "[7,149,16]uint64"
    finalists = "[7,16]uint64"
    index = "int64"
    rotary = [weights["headscales"], projected, index, index]
    mix = [weights["shifts"], index]
    return {
        "initialize": CudaOperation("deepx/infer/prepare", [], [features, cache], 5 * 2 * geometry.context * 8, 128),
        "capture": CudaOperation("deepx/transform", [hidden, index, index], ["rW " + features], 512, 256),
        "fusion": CudaOperation("deepx/model/dflash2/update", [weights["fusion"], index, features], [hidden], 1024, 128),
        "normalize": CudaOperation("deepx/model/dflash2/update", [weights["scales"], index, index, hidden], [hidden], 32, 128),
        "history": CudaOperation("deepx/model/dflash2/update", [weights["projection"], index, index, hidden], [projected], 512, 128),
        "cache": CudaOperation("deepx/model/dflash2/update", ["r " + weights["headscales"], "r " + projected, index, index, index], ["rw " + cache], 256, 128),
        "mask": CudaOperation("deepx/model/dflash2/propose", [index], [geometry.sequence], geometry.context // 512, 512),
        "coefficients": CudaOperation("deepx/model/dflash2/propose", [weights["coefficients"], index, hidden], [coefficients], 256, 128),
        "mix": CudaOperation("deepx/model/dflash2/propose", [*mix, hidden, coefficients], [hidden], 128, 256),
        "project": CudaOperation("deepx/model/dflash2/propose", [weights["projection"], index, hidden], [projected], 1536, 128),
        "rotary": CudaOperation("deepx/model/dflash2/propose", rotary, [query, "rW " + cache], 320, 128),
        "attention": CudaOperation("deepx/model/dflash2/propose", [query, cache, index, index, index], [hidden], 256, 128),
        "output": CudaOperation("deepx/model/dflash2/propose", [weights["attention"], index, hidden], [update], 1024, 128),
        "silu_product": CudaOperation("deepx/model/dflash2/propose", [weights["expansion"], index, hidden], [product], 3072, 128),
        "down": CudaOperation("deepx/model/dflash2/propose", [weights["contraction"], index, product], [update], 1024, 128),
        "residual": CudaOperation("deepx/model/dflash2/propose", [*mix, update, coefficients], ["RW " + hidden], 128, 256),
        "final_norm": CudaOperation("deepx/model/dflash2/propose", [weights["scales"], hidden], [update], 8, 128),
        "selection": CudaOperation("deepx/model/dflash2/propose", [weights["selection"], update], [selection], 64, 128),
        "shortlist": CudaOperation("deepx/model/dflash2/propose", [scores], [shortlist], 7 * 149, 256),
        "merge": CudaOperation("deepx/model/dflash2/propose", [shortlist], [finalists], 7, 256),
        "choose": CudaOperation("deepx/model/dflash2/propose",
            [weights["transitions"], scores, selection, finalists, index],
            ["RW " + geometry.sequence],
            1,
            32,
        ),
    }


matrix_heights = (1, 2, *range(4, 33, 4))
matrix_dimensions = """
__device__ __forceinline__ int matrix_rows(long long rows) {
    if (rows < 1 || rows > 32) __trap();
    return rows <= 2 ? rows : (rows + 3) & ~3;
}
"""


def draft_definitions(geometry, operations):
    constants = f"""
enum {{
    Context={geometry.context}, Hidden=4096, KeyWidth=1024, QueryWidth=4096,
    Projection=6144, Intermediate=12288, Group=1, HeadWidth=128, Heads=32, KeyHeads=8
}};
"""
    constants += matrix_dimensions
    precision, dot = weight_math(False)
    declarations = []

    def kernel(name, parameters, body, helpers=""):
        source = constants + helpers + f'extern "C" __global__ void _{name}({parameters}) {{\n{body}\n}}\n'
        declarations.append(operations[name].implementation(name, source))

    kernel(
        "initialize",
        "float *features, float *cache",
        """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 32 * 5 * Hidden) features[index] = 0;
    cache[index] = 0;""",
    )
    kernel(
        "capture",
        "const float *hidden, long long layer, long long rows, float *features",
        """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (layer < 2 || layer > 34 || layer % 8 != 2) __trap();
    if (index < matrix_rows(rows) * Hidden) features[(index / Hidden * 5 + layer / 8) * Hidden + index % Hidden] = hidden[index];""",
    )
    kernel(
        "mask",
        "long long token, long long *tokens",
        """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    tokens[index] = index ? 151669 : token;""",
    )
    kernel(
        "normalize",
        "const Stored *weights, long long phase, long long rows, const float *input, float *output",
        """
    if ((unsigned long long)phase >= 12) __trap();
    if (blockIdx.x >= matrix_rows(rows)) return;
    input += Hidden * blockIdx.x;"""
        + scale_rows("phase * Hidden"),
        precision,
    )
    kernel(
        "final_norm",
        "const Stored *weights, const float *input, float *output",
        "    input += Hidden * blockIdx.x;" + scale_rows("10 * Hidden"),
        precision,
    )

    def project(name, width, columns, layers=1, prefill=False):
        parameters = "const Stored *weights, "
        argument = ""
        address = "column"
        offset = "0"
        if layers > 1:
            parameters += "long long layer, "
            argument = "layer, "
            address = f"layer * {columns} + column"
        if name == "history":
            offset = "QueryWidth"
        signature = parameters + "const float *input, float *output"
        write = "result[row]"
        expansion = ""
        if name == "silu_product":
            address = "(2 * layer + 1) * Intermediate + column"
            expansion = """
    float gate[Rows];
    dot<Rows, Hidden>(input, gate, weights + (2 * layer * Intermediate + column) * Hidden);"""
            write = "gate[row] / (1.0f + expf(-gate[row])) * result[row]"
        product = (
            dot
            + f"""
template<int Rows> __device__ __forceinline__ void project({signature}) {{
    int column = (blockIdx.x * blockDim.x + threadIdx.x) / 32 + {offset};
    float result[Rows];{expansion}
    dot<Rows, {width}>(input, result, weights + ({address}) * {width});
    if (!(threadIdx.x & 31))
        for (int row = 0; row < Rows; ++row) output[row * {columns} + column] = {write};
}}
"""
        )
        body = f"    if ((unsigned long long)layer >= {layers}) __trap();\n" if layers > 1 else ""
        if prefill:
            signature = parameters + "long long rows, const float *input, float *output"
            body += "    switch (matrix_rows(rows)) {\n"
            for rows in matrix_heights:
                body += f"        case {rows}: project<{rows}>(weights, {argument}input, output); return;\n"
            body += "        default: __trap();\n    }"
        else:
            body += f"    project<8>(weights, {argument}input, output);"
        kernel(name, signature, body, product)

    project("fusion", 20480, 4096, prefill=True)
    project("history", 4096, 6144, 5, True)
    project("project", 4096, 6144, 5)
    project("coefficients", 4096, 1024, 10)
    project("output", 4096, 4096, 5)
    project("silu_product", 4096, 12288, 5)
    project("down", 12288, 4096, 5)
    project("selection", 4096, 256)
    for side, name in enumerate(("mix", "residual")):
        update = "+" if side else ""
        kernel(
            name,
            "const Stored *shifts, long long phase, const float *values, const float *coefficients, float *output",
            f"""
    if ((unsigned long long)phase >= 10) __trap();
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int column = index % Hidden;
    int row = index / Hidden;
    shifts += (phase * 4 + {side * 2}) * Hidden + column;
    coefficients += (row * 4 + {side * 2}) * 256 + column / 16;
    float value = values[index] * (decode(shifts[0]) + coefficients[0]);
    if (row > 0) value += values[index - Hidden] * (decode(shifts[Hidden]) + coefficients[256]);
    output[index] {update}= value;""",
            precision,
        )

    for keys_only, name in ((True, "cache"), (False, "rotary")):
        header = "const Stored *scales, const float *projected, long long layer, long long start, "
        header += ("long long rows, " if keys_only else "float *query, ") + "float *cache"
        rotation, body = rotation_math(geometry, keys_only=keys_only, packed=True)
        blocks = 8 if keys_only else 40
        kernel(
            name,
            header,
            f"""
    int row = blockIdx.x / {blocks};
    if (row >= {"rows" if keys_only else "8"}) return;
    if ((unsigned long long)layer >= 5 || (unsigned long long)start >= Context - row) __trap();
    int position = start + row;
    projected += row * Projection;
    {"" if keys_only else "query += row * QueryWidth;"}
    int index = (blockIdx.x % {blocks}) * blockDim.x + threadIdx.x + {4096 if keys_only else 0};
"""
            + body,
            rotation,
        )
    kernel(
        "attention",
        "const float *query, const float *cache, long long layer, long long begin, long long anchor, float *output",
        """
    if ((unsigned long long)layer >= 5 || begin < 0 || anchor < begin || anchor > Context - 8) __trap();
    int row = blockIdx.x / Heads;
    int first = max((int)begin, (int)anchor - 2048);
    int position = anchor + 7 - first;
    attend<1>(query + row * QueryWidth, cache + first * KeyWidth, layer,
              blockIdx.x % Heads, position, output + row * QueryWidth);""",
        attend_rows(),
    )

    order = """
#include <cub/block/block_radix_sort.cuh>
__device__ __forceinline__ unsigned long long priority(float value, unsigned int token) {
    if (!isfinite(value)) __trap();
    unsigned int bits = __float_as_uint(value);
    unsigned int key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    return ((unsigned long long)key << 32) | ~token;
}
"""
    for name, source, items, groups, columns in (
        ("shortlist", "float", 4, 149, 151936),
        ("merge", "unsigned long long", 10, 1, 2384),
    ):
        read = "priority(values[(row + 1) * 151936 + column], column)" if groups == 149 else "values[row * 2384 + column]"
        kernel(
            name,
            f"const {source} *values, unsigned long long *output",
            f"""
    using Sort = cub::BlockRadixSort<unsigned long long,256,{items}>;
    __shared__ typename Sort::TempStorage storage;
    int row = blockIdx.x / {groups};
    int group = blockIdx.x % {groups};
    unsigned long long keys[{items}] = {{}};
    for (int offset = 0; offset < {items}; ++offset) {{
        int column = (group * 256 + threadIdx.x) * {items} + offset;
        if (column < {columns}) keys[offset] = {read};
    }}
    Sort(storage).SortDescending(keys);
    for (int offset = 0; offset < {items}; ++offset) {{
        int index = threadIdx.x * {items} + offset;
        if (index < 16) output[blockIdx.x * 16 + index] = keys[offset];
    }}""",
            order,
        )
    kernel(
        "choose",
        "const Stored *tables, const float *scores, const float *selection, const unsigned long long *finalists, long long position, long long *sequence",
        """
    if ((unsigned long long)position > Context - 8) __trap();
    unsigned int previous = sequence[position];
    int lane = threadIdx.x;
    for (int row = 1; row < 8; ++row) {
        unsigned int token = ~(unsigned int)finalists[(row - 1) * 16 + (lane & 15)];
        if (token >= 151936 || previous >= 151936) __trap();
        float sum = 0.0f;
        const Stored *before = tables + previous * 256;
        const Stored *after = tables + (151936 + token) * 256;
        for (int column = 0; column < 256; ++column) {
            float left = decode(before[column]) * selection[row * 256 + column];
            sum += __fmul_rn(left,decode(after[column]));
        }
        unsigned long long key = priority(scores[row * 151936 + token] + sum, token);
        for (int distance = 8; distance; distance >>= 1) {
            unsigned long long proposal = __shfl_xor_sync(0xffffffffu,key,distance);
            if (key < proposal) key = proposal;
        }
        previous = ~(unsigned int)key;
        if (!lane) sequence[position + row] = previous;
    }""",
        precision + order,
    )
    return declarations


def weight_math(quantized):
    if quantized:
        precision = """
#include <cuda_fp16.h>
struct Stored { unsigned short scale; signed char values[32]; };
static_assert(sizeof(Stored)==34);
using Scale = float;
__device__ __forceinline__ float decode(float value) { return value; }
__device__ __forceinline__ float weight(const Stored *weights, long long index) {
    const Stored &block = weights[index / 32];
    return __half2float(__ushort_as_half(block.scale)) * block.values[index & 31];
}
"""
        load_values = """
    const Stored &block = weights[index / 32];
    float scale = __half2float(__ushort_as_half(block.scale));
    auto pairs = reinterpret_cast<const char2 *>(block.values + (index & 31));
    return make_float4(scale * pairs[0].x, scale * pairs[0].y, scale * pairs[1].x, scale * pairs[1].y);"""
    else:
        precision = """
using Stored = unsigned short;
using Scale = Stored;
__device__ __forceinline__ float decode(Stored bits) {
    return __uint_as_float((unsigned)bits << 16);
}
__device__ __forceinline__ float weight(const Stored *weights, long long index) {
    return decode(weights[index]);
}
"""
        load_values = """
    uint2 pair = *reinterpret_cast<const uint2 *>(weights + index);
    return make_float4(__uint_as_float(pair.x << 16), __uint_as_float(pair.x & 0xffff0000u),
                       __uint_as_float(pair.y << 16), __uint_as_float(pair.y & 0xffff0000u));"""
    dot = (
        precision
        + """
__device__ __forceinline__ float4 load_four(const Stored *weights, int index) {
"""
        + load_values
        + """
}

template<int Rows, int Width, int Columns=1, typename... Sources>
__device__ __forceinline__ void dot(const float *input, float *result, Sources... sources) {
    constexpr int Projections = sizeof...(sources);
    const Stored *matrix[] = {sources...};
    input += ((threadIdx.x / 32) % Columns) * (Rows / Columns) * Width;
    for (int row = 0; row < Rows * Projections; ++row) result[row] = 0.0f;
    for (int index = (threadIdx.x & 31) * 4; index < Width; index += 128) {
        float4 coefficients[Projections * Columns];
        #pragma unroll
        for (int part = 0; part < Projections * Columns; ++part)
            coefficients[part] = load_four(matrix[part / Columns] + (part % Columns) * (Width / Group), index);
        #pragma unroll
        for (int row = 0; row < Rows / Columns; ++row) {
            float4 values = *reinterpret_cast<const float4 *>(input + row * Width + index);
            #pragma unroll
            for (int part = 0; part < Projections * Columns; ++part) {
                int offset = (part / Columns) * Rows + row * Columns + part % Columns;
                result[offset] = fmaf(coefficients[part].x, values.x, result[offset]);
                result[offset] = fmaf(coefficients[part].y, values.y, result[offset]);
                result[offset] = fmaf(coefficients[part].z, values.z, result[offset]);
                result[offset] = fmaf(coefficients[part].w, values.w, result[offset]);
            }
        }
    }
    for (int distance = 16; distance; distance >>= 1)
        for (int row = 0; row < Rows * Projections; ++row)
            result[row] += __shfl_down_sync(0xffffffffu, result[row], distance);
}
"""
    )
    return precision, dot


def scale_rows(scale, epsilon=1e-6):
    return f"""
    output += Hidden * blockIdx.x;
    __shared__ float squares[128];
    int lane = threadIdx.x;
    float sum = 0.0f;
    for (int index = lane; index < Hidden; index += 128) sum += input[index] * input[index];
    squares[lane] = sum;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {{
        if (lane < stride) squares[lane] += squares[lane + stride];
        __syncthreads();
    }}
    float inverse = rsqrtf(squares[0] * (1.0f / Hidden) + {epsilon}f);
    for (int index = lane; index < Hidden; index += 128)
        output[index] = input[index] * inverse * decode(weights[{scale} + index]);"""


def rotation_math(geometry, keys_only=False, packed=False):
    frequencies, scale = geometry.rotation
    rotation = "__device__ __constant__ double frequencies[] = {" + ", ".join(map(repr, frequencies)) + "};\n"
    normalize = (
        """
    __shared__ float normalized[128];
    int lane = threadIdx.x;
    float value = projected[index];
    normalized[lane] = value * value;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (lane < stride) normalized[lane] += normalized[lane + stride];
        __syncthreads();
    }
    float inverse = rsqrtf(normalized[0] * (1.0f / HeadWidth) + 0.000001f);
    __syncthreads();
    normalized[lane] = value * inverse * decode(scales[(layer * 2 + (index >= QueryWidth)) * HeadWidth + lane]);
    __syncthreads();
    const float *head = normalized;"""
        if geometry.family == "qwen3"
        else """
    const float *head = projected + index - dimension;"""
    )

    if geometry.family == "qwen3":
        rotation += weight_math(not packed)[0]
    write_query = "" if keys_only else "    if (index < QueryWidth) query[index] = rotated;\n    else "
    body = (
        """    int dimension = index % HeadWidth;
"""
        + normalize
        + """
    constexpr int Half = HeadWidth / 2;
    double angle = (double)position * frequencies[dimension % Half];
    double sine, cosine;
    sincos(angle, &sine, &cosine);
    float other = dimension < Half ? -head[dimension + Half] : head[dimension - Half];
    float rotated = (head[dimension] * cosine + other * sine) * """
        + repr(scale)
        + """;
"""
        + write_query
        + """{
        int offset = (layer * 2 * Context + position) * KeyWidth + index - QueryWidth;
        cache[offset] = rotated;
        cache[offset + Context * KeyWidth] = projected[index + KeyWidth];
    }"""
    )
    return rotation, body


def attention_summary():
    return (
        "constexpr int Tile = "
        + str(attention_tile)
        + ";"
        + """
struct Attention {
    float maximum = -__int_as_float(0x7f800000);
    float denominator = 0.0f, answer = 0.0f;
    __device__ void add(float peak, float sum, float weighted) {
        float next = fmaxf(maximum, peak);
        float previous = expf(maximum - next);
        float current = expf(peak - next);
        answer = fmaf(answer, previous, weighted * current);
        denominator = fmaf(denominator, previous, sum * current);
        maximum = next;
    }
};
"""
    )


def attend_rows(paged=False):
    parameters = ", const unsigned char *pages" if paged else ""
    shift = " + pages[(offset + time) / PageSize] * CacheStride" if paged else ""
    traverse = """
            for (int time = 0; time < length; ++time) {
                float value = values[time * KeyWidth + lane];"""
    if paged:
        traverse = """
            for (int start = 0; start < length; start += PageSize) {
                const float *page = values + pages[(offset + start) / PageSize] * CacheStride;
                for (int time = start; time < min(length, start + PageSize); ++time) {
                    float value = page[time * KeyWidth + lane];"""
    return (
        attention_summary()
        + """
template<int Channels, bool Partial=false>
__device__ __forceinline__ void attend(const float *query, const float *cache, int layer, int head,
                                       int position, float *output"""
        + parameters
        + """) {
    int lane = threadIdx.x;
    int column = lane & 31;
    const float *keys = cache + layer * 2 * Context * KeyWidth + (head / (Heads / KeyHeads)) * HeadWidth;
    query += head * HeadWidth;
    __shared__ float probabilities[Channels][Tile];
    __shared__ float reduction[Channels][128];
    Attention state[Channels];
    for (int offset = 0; offset <= position; offset += Tile) {
        int length = min(Tile, position + 1 - offset);
        for (int time = lane / 32; time < length; time += 4) {
            const float *key = keys + (offset + time) * KeyWidth"""
        + shift
        + """;
            #pragma unroll
            for (int channel = 0; channel < Channels; ++channel) {
                const float *base = query + channel * HeadWidth;
                float score = base[column] * key[column] + base[column + 32] * key[column + 32];
                for (int index = column + 64; index < HeadWidth; index += 32)
                    score = fmaf(base[index], key[index], score);
                for (int distance = 16; distance; distance >>= 1)
                    score += __shfl_down_sync(0xffffffffu, score, distance);
                if (!column) probabilities[channel][time] = score * rsqrtf((float)HeadWidth);
            }
        }
        __syncthreads();
        float peaks[Channels];
        for (int channel = 0; channel < Channels; ++channel) {
            float peak = -__int_as_float(0x7f800000);
            for (int time = lane; time < length; time += 128)
                peak = fmaxf(peak, probabilities[channel][time]);
            reduction[channel][lane] = peak;
        }
        __syncthreads();
        for (int stride = 64; stride; stride >>= 1) {
            if (lane < stride)
                for (int channel = 0; channel < Channels; ++channel)
                    reduction[channel][lane] = fmaxf(reduction[channel][lane], reduction[channel][lane + stride]);
            __syncthreads();
        }
        for (int channel = 0; channel < Channels; ++channel)
            peaks[channel] = reduction[channel][0];
        __syncthreads();
        for (int channel = 0; channel < Channels; ++channel) {
            float sum = 0.0f;
            for (int time = lane; time < length; time += 128) {
                float probability = expf(probabilities[channel][time] - peaks[channel]);
                probabilities[channel][time] = probability;
                sum += probability;
            }
            reduction[channel][lane] = sum;
        }
        __syncthreads();
        for (int stride = 64; stride; stride >>= 1) {
            if (lane < stride)
                for (int channel = 0; channel < Channels; ++channel)
                    reduction[channel][lane] += reduction[channel][lane + stride];
            __syncthreads();
        }
        if (lane < HeadWidth) {
            const float *values = keys + (Context + offset) * KeyWidth;
            float weighted[Channels] = {};"""
        + traverse
        + """
                #pragma unroll
                for (int channel = 0; channel < Channels; ++channel)
                    weighted[channel] = fmaf(probabilities[channel][time], value, weighted[channel]);
            }"""
        + ("\n            }" if paged else "")
        + """
            for (int channel = 0; channel < Channels; ++channel)
                state[channel].add(peaks[channel], reduction[channel][0], weighted[channel]);
        }
        __syncthreads();
    }
    if (Partial) {
        if (lane < HeadWidth) output[lane] = state[0].answer;
        if (!lane) {
            output[HeadWidth] = state[0].maximum;
            output[HeadWidth + 1] = state[0].denominator;
        }
    } else if (lane < HeadWidth) {
        for (int channel = 0; channel < Channels; ++channel)
            output[(head + channel) * HeadWidth + lane] = position < 0 ? 0.0f : state[channel].answer / state[channel].denominator;
    }
}
"""
    )


def decoder_definitions(geometry, operations):
    lanes = geometry.lanes
    constants = f"""
enum {{
    Context={geometry.context}, Layers={geometry.layers}, Hidden={geometry.hidden}, Intermediate={geometry.intermediate},
    Heads={geometry.heads}, HeadWidth={geometry.width}, KeyWidth={geometry.keys},
    QueryWidth={geometry.queries}, KeyHeads={geometry.key_heads}, Projection={geometry.projection},
    RotaryBlocks=(QueryWidth+KeyWidth)/128, Group={32 if geometry.quantized else 1},
    Lanes={lanes}, CacheStride=Layers*2*Context*KeyWidth, Vocabulary={geometry.vocabulary},
    PageSize={prefix_page}, PageCount=Context/PageSize,
    SortBlocks={geometry.sort_blocks}, ScanBlocks={geometry.scan_blocks}, ScanCapacity=ScanBlocks*256
}};
"""
    constants += matrix_dimensions
    constants += (
        """
using Positions = long long;
__device__ __forceinline__ int request(Positions, int) { return 0; }
__device__ __forceinline__ int coordinate(Positions position, int row) {
    if ((unsigned long long)position >= Context - row) __trap();
    return position + row;
}
"""
        if lanes == 1
        else """
using Positions = const long long *;
__device__ __forceinline__ int request(Positions positions, int row) {
    long long lane = positions[2 * row];
    if ((unsigned long long)lane >= Lanes) __trap();
    return lane;
}
__device__ __forceinline__ int coordinate(Positions positions, int row) {
    long long index = positions[2 * row + 1];
    if (index < -1 || index >= Context) __trap();
    return index;
}
"""
    )
    definitions = []

    def kernel(name, parameters, body, helpers=""):
        source = constants + helpers + f'extern "C" __global__ void _{name}({parameters}) {{\n{body}\n}}\n'
        definitions.append(operations[name].implementation(name, source))

    precision, dot = weight_math(geometry.quantized)
    if lanes == 1:
        kernel(
            "initialize",
            "float *cache, float *representations",
            """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    cache[index] = 0;
    if (index < Context * Hidden) representations[index] = 0;""",
        )
        kernel(
            "fork",
            "const float *source, long long length, const float *states, float *copy, float *representations",
            """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int position = (index / KeyWidth) % Context;
    copy[index] = position < length ? source[index] : 0;
    if (index < Context * Hidden) representations[index] = index / Hidden < length ? states[index] : 0;""",
        )
        kernel(
            "remember",
            "const float *hidden, long long position, long long rows, float *representations",
            """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int row = index / Hidden;
    if (row < rows) representations[coordinate(position, row) * Hidden + index % Hidden] = hidden[index];""",
        )
        kernel(
            "prefix",
            "const long long *prompt, unsigned long long length, long long *sequence",
            """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    sequence[index] = index < length ? prompt[index] : 0;""",
        )
    else:
        kernel("initialize", "float *cache", "    cache[blockIdx.x * blockDim.x + threadIdx.x] = 0.0f;")
        kernel(
            "empty",
            "long long *sequence, long long *progress, unsigned char *pages",
            """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    sequence[index] = 0;
    if (index < 5 * Lanes) progress[index] = -1;
    if (index < Lanes * PageCount) pages[index] = index / PageCount;""",
        )
        kernel(
            "prefix",
            "const long long *prompt, unsigned long long length, const long long *requests, long long begin, long long page, long long *sequence, long long *progress, unsigned char *pages, long long *waiting",
            """
    __shared__ int sources[Lanes], reused[Lanes];
    int lane = threadIdx.x / 32;
    int column = threadIdx.x % 32;
    long long size = 0, limit = 0;
    if (lane < Lanes) {
        size = requests[3 * lane];
        limit = requests[3 * lane + 1];
        int source = lane, best = 0;
        if (size > 0) {
            for (int previous = 0; previous < lane; ++previous)
                begin += max(0LL, requests[3 * previous]);
            if (size > Context || limit < 1 || limit > Context + 1 - size || (unsigned long long)(begin + size) > length) __trap();
            if (page && page != PageSize) __trap();
            for (int candidate = 0; page && candidate < Lanes; ++candidate) {
                if (progress[5 * candidate] >= 0) continue;
                int match = min(size - 1, progress[5 * candidate + 1] + 1);
                if (match < best + PageSize) continue;
                for (int index = column; index < match; index += 32)
                    if (prompt[begin + index] != sequence[candidate * Context + index]) {
                        match = index;
                        break;
                    }
                for (int stride = 16; stride; stride >>= 1)
                    match = min(match, __shfl_down_sync(0xffffffffu, match, stride));
                match = __shfl_sync(0xffffffffu, match, 0) / PageSize * PageSize;
                if (match > best) {
                    source = candidate;
                    best = match;
                }
            }
        }
        if (!column) {
            sources[lane] = source;
            reused[lane] = best;
        }
    }
    __syncthreads();
    int number = threadIdx.x;
    if (number < PageCount) {
        int slots[Lanes];
        unsigned available = (1u << Lanes) - 1;
        for (int target = 0; target < Lanes; ++target) {
            int prior = requests[3 * target] <= 0 ? target : number * PageSize < reused[target] ? sources[target] : -1;
            slots[target] = prior < 0 ? -1 : pages[prior * PageCount + number];
            if (prior >= 0) available &= ~(1u << slots[target]);
        }
        for (int target = 0; target < Lanes; ++target) {
            if (slots[target] < 0) {
                slots[target] = __ffs(available) - 1;
                available &= available - 1;
            }
            pages[target * PageCount + number] = slots[target];
        }
    }
    if (lane >= Lanes) return;
    progress += 5 * lane;
    if (size > 0)
        for (int index = column; index < size; index += 32)
            sequence[lane * Context + index] = prompt[begin + index];
    if (column) return;
    if (size > 0) {
        progress[0] = reused[lane];
        progress[1] = size - 1;
        progress[2] = size - 1 + limit;
        progress[3] = requests[3 * lane + 2];
        progress[4] = 0;
    } else if (size < 0 && progress[0] >= 0) {
        progress[0] = progress[1] = -1;
    }
    waiting[lane] = progress[0] < 0 ? 0 : max(0LL, progress[1] - progress[0]);""",
        )
        kernel(
            "schedule",
            "long long stride, long long *progress, long long *positions",
            """
    if ((unsigned long long)stride > 32) __trap();
    for (int row = 0; row < 32; ++row) {
        positions[2 * row] = row % Lanes;
        positions[2 * row + 1] = -1;
    }
    int row = stride ? 0 : Lanes;
    for (int sweep = 0; row < 32 && (!stride || sweep < stride); ++sweep) {
        int start = row;
        for (int lane = 0; lane < Lanes && row < 32; ++lane) {
            long long *state = progress + 5 * lane;
            if (state[0] < 0 || state[0] >= state[1]) continue;
            positions[2 * row] = lane;
            positions[2 * row + 1] = state[0]++;
            ++row;
        }
        if (row == start) break;
    }
    if (!stride) {
        for (int lane = 0; lane < Lanes; ++lane) {
            long long *state = progress + 5 * lane;
            if (state[0] >= state[1]) positions[2 * lane + 1] = state[0];
        }
    }""",
        )
    kernel(
        "embedding",
        "const Stored *weights, const long long *tokens, Positions positions, long long rows, float *output",
        """
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int row = index / Hidden;
    if (row >= matrix_rows(rows)) return;
    int position = row < rows ? coordinate(positions, row) : -1;
    if (position < 0) {
        output[index] = 0.0f;
        return;
    }
    long long token = tokens[request(positions, row) * Context + position];
    if ((unsigned long long)token >= Vocabulary) __trap();
    output[index] = weight(weights, Hidden * token + index % Hidden);""",
        precision,
    )

    for operator, scale in (
        ("attention_norm", "2 * layer * Hidden"),
        ("feedforward_norm", "(2 * layer + 1) * Hidden"),
        ("final_norm", "2 * Layers * Hidden"),
    ):
        final = operator == "final_norm"
        arguments = (
            "const Scale *weights, "
            + ("" if final else "long long layer, ")
            + "long long rows, const float *input, float *output"
        )
        normalize_rows = scale_rows(scale, geometry.epsilon)
        if final and lanes == 1:
            kernel(
                "verify_norm",
                "const Scale *weights, const float *input, long long position, float *output",
                "    input += Hidden * coordinate(position, blockIdx.x);" + normalize_rows,
                precision,
            )
            arguments = (
                "const Scale *weights, long long rows, const float *input, unsigned long long elements, float *output"
            )
            offset = """
    if (rows < 1 || rows > elements / Hidden) __trap();
    input += Hidden * (rows - 1);"""
        else:
            offset = """
    if (blockIdx.x >= matrix_rows(rows)) return;
    input += Hidden * blockIdx.x;"""
        kernel(operator, arguments, offset + normalize_rows, precision)

    def matrix(name, width, height, formula, residual=False):
        parameters = "const Stored *weights, long long layer, long long rows, const float *input, "
        inputs = "weights, layer, input, "
        products = name == "silu_product"
        if products and geometry.quantized:
            parameters = "const Stored *gates, " + parameters
            inputs = "gates, " + inputs
        if name == "project" and geometry.family == "qwen2":
            parameters = parameters.replace("long long layer", "const Scale *biases, long long layer")
            inputs = "weights, biases, layer, input, "
            formula += " + decode(biases[layer * Projection + column + row % Columns])"
        if residual:
            parameters += "const float *residual, "
            inputs += "residual, "
        parameters += "float *output"
        inputs += "output"
        columns = "Rows >= 24 ? 4 : (Rows >= 16 ? 2 : 1)" if products else "Rows >= 16 ? 4 : (Rows >= 8 ? 2 : 1)"
        multiply = f"""
    float values[Rows];
    dot<Rows, {width}, Columns>(input, values, weights + offset);"""
        if products:
            gate = "gates + offset" if geometry.quantized else "weights + offset + layer * Intermediate * Stride"
            expansion = "weights + offset" if geometry.quantized else "gate + Intermediate * Stride"
            multiply = f"""
    const Stored *gate = {gate};
    const Stored *expansion = {expansion};
    float values[2 * Rows];
    if (Rows == 1) {{
        dot<1, Hidden>(input, values, gate);
        dot<1, Hidden>(input, values + 1, expansion);
    }} else dot<Rows, Hidden, Columns>(input, values, gate, expansion);"""
        helper = (
            dot
            + f"""
template<int Rows>
__device__ __forceinline__ void multiply({parameters.replace("long long rows, ", "")}) {{
    constexpr int Columns = {columns};
    constexpr int Stride = {width} / Group;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int column = warp / Columns * Columns;
    long long offset = (layer * {height} + column) * Stride;{multiply}
    if (!(threadIdx.x & 31)) {{
        int start = (warp % Columns) * (Rows / Columns) * {height} + column;
        for (int row = 0; row < Rows; ++row) {{
            int index = start + (row / Columns) * {height} + row % Columns;
            output[index] = {formula};
        }}
    }}
}}
"""
        )
        body = "    switch (matrix_rows(rows)) {\n"
        for count in matrix_heights:
            body += f"        case {count}: multiply<{count}>({inputs}); return;\n"
        kernel(name, parameters, body + "        default: __trap();\n    }", helper)

    matrix("project", "Hidden", "Projection", "values[row]")
    matrix("attention_residual", "QueryWidth", "Hidden", "values[row] + residual[index]", True)
    matrix("feedforward_residual", "Intermediate", "Hidden", "values[row] + residual[index]", True)
    matrix("silu_product", "Hidden", "Intermediate", "values[row] / (1.0f + expf(-values[row])) * values[Rows + row]")
    rotation, rotary = rotation_math(geometry)
    head_scale = "const float *scales, " if geometry.family == "qwen3" else ""
    route = "const unsigned char *pages, " if lanes > 1 else ""
    placement = (
        "    cache += pages[request(positions, row) * PageCount + position / PageSize] * CacheStride;"
        if lanes > 1
        else ""
    )
    kernel(
        "rotary",
        head_scale
        + "const float *projected, long long layer, Positions positions, long long rows, "
        + route
        + "float *query, float *cache",
        """
    int row = blockIdx.x / RotaryBlocks;
    if (row >= rows) return;
    int position = coordinate(positions, row);
    if (position < 0) return;
"""
        + placement
        + """
    projected += row * Projection;
    query += row * QueryWidth;
    if ((unsigned long long)layer >= Layers) __trap();
    int index = (blockIdx.x % RotaryBlocks) * blockDim.x + threadIdx.x;
"""
        + rotary,
        rotation,
    )

    channels = math.gcd(2, geometry.heads // geometry.key_heads)
    pages = ", pages + request(positions, row) * PageCount" if lanes > 1 else ""
    arguments = (
        f"query + row * QueryWidth, cache, layer, head, coordinate(positions, row), output + row * QueryWidth{pages}"
    )
    padding = """
    if (blockIdx.x >= rows * Heads) {
        if (blockIdx.x < matrix_rows(rows) * Heads && threadIdx.x < HeadWidth)
            output[blockIdx.x * HeadWidth + threadIdx.x] = 0;
        return;
    }"""
    single = f"""
    int row = blockIdx.x / Heads;
    int head = blockIdx.x % Heads;
    attend<1>({arguments});"""
    grouped = (
        f"""
    if (rows * (Heads / {channels}) >= 128) {{
        if (blockIdx.x >= (int)rows * (Heads / {channels})) return;
        int row = blockIdx.x % (int)rows;
        int head = blockIdx.x / (int)rows * {channels};
        attend<{channels}>({arguments});
        return;
    }}"""
        if channels > 1
        else ""
    )
    kernel(
        "attention",
        "const float *query, const float *cache, long long layer, Positions positions, long long rows, "
        + route
        + "float *output",
        padding + grouped + single,
        attend_rows(lanes > 1),
    )

    if geometry.partition_attention:
        kernel(
            "partition_attention",
            "const float *query, const float *cache, long long layer, long long last, float *output",
            """
    if ((unsigned long long)layer >= Layers || (unsigned long long)last >= Context) __trap();
    int head = blockIdx.x % Heads;
    int part = blockIdx.x / Heads;
    int first = part * Tile;
    if (first > last) return;
    output += (head * (Context / Tile) + part) * (HeadWidth + 2);
    attend<1, true>(query, cache + first * KeyWidth, layer, head, min((int)last - first, Tile - 1), output);""",
            attend_rows(),
        )
        kernel(
            "merge_attention",
            "const float *partial, long long position, float *output",
            """
    if ((unsigned long long)position >= Context) __trap();
    int head = blockIdx.x;
    int lane = threadIdx.x;
    constexpr int Width = HeadWidth + 2;
    partial += head * (Context / Tile) * Width;
    Attention state;
    for (int part = 0; part <= position / Tile; ++part) {
        const float *fragment = partial + part * Width;
        state.add(fragment[HeadWidth], fragment[HeadWidth + 1], fragment[lane]);
    }
    output[head * HeadWidth + lane] = state.answer / state.denominator;""",
            attention_summary(),
        )

    def vocabulary(name, rows):
        kernel(
            name,
            "const Stored *weights, const float *input, float *output",
            f"""
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    float values[{rows}];
    dot<{rows},Hidden>(input, values, weights + row * (Hidden / Group));
    if (!(threadIdx.x & 31))
        for (int lane = 0; lane < {rows}; ++lane) output[lane * Vocabulary + row] = values[lane];""",
            dot,
        )

    vocabulary("scores", lanes)
    if lanes == 1:
        vocabulary("verify_scores", geometry.verification_rows)
    penalty_parameters = "double penalty, long long length, const long long *history, long long prompt, double presence, double frequency, float *scores"
    penalty_position = ""
    if lanes > 1:
        penalty_parameters = "const double *parameters, unsigned long long count, const long long *progress, Positions positions, const long long *history, float *scores"
        penalty_position = """
    int length = coordinate(positions, blockIdx.x) + 1;
    if (!length) return;
    progress += 5 * blockIdx.x;
    if ((unsigned long long)progress[3] >= count / 6) __trap();
    parameters += 6 * progress[3];
    double penalty = parameters[3], presence = parameters[4], frequency = parameters[5];
    if (penalty == 1 && !presence && !frequency) return;
    int prompt = progress[1] + 1;
    history += blockIdx.x * Context;
    scores += blockIdx.x * Vocabulary;"""
    penalize = """
    constexpr int Words = Vocabulary / 32;
    __shared__ unsigned int present[Words];
    for (int word = threadIdx.x; word < Words; word += blockDim.x) present[word] = 0;
    __syncthreads();
    for (int index = threadIdx.x; index < length; index += blockDim.x) {
        long long token = history[index];
        if ((unsigned long long)token >= Vocabulary) __trap();
        atomicOr(present + (token >> 5), 1u << (token & 31));
    }
    __syncthreads();
    for (int word = threadIdx.x; word < Words; word += blockDim.x) {
        for (unsigned int bits = present[word]; bits; bits &= bits - 1) {
            int token = 32 * word + __ffs(bits) - 1;
            float score = scores[token];
            score = score < 0 ? score * (float)penalty : score / (float)penalty;
            if (presence || frequency) {
                int occurrences = 0;
                for (int index = prompt; index < length; ++index) occurrences += history[index] == token;
                if (occurrences) score -= __fadd_rn((float)presence, __fmul_rn((float)frequency, occurrences));
            }
            scores[token] = score;
        }
    }"""
    kernel("penalize", penalty_parameters, penalty_position + penalize)
    if lanes == 1:
        kernel(
            "verify_penalize",
            penalty_parameters,
            """
    length += blockIdx.x;
    scores += blockIdx.x * Vocabulary;"""
            + penalize,
        )
    selection = "const float *scores, long long next, long long *sequence, long long *selected"
    begin = end = ""
    if lanes > 1:
        selection = (
            "const float *scores, long long *sequence, long long *selected, long long *positions, long long *progress"
        )
        stops = " || ".join(f"best[0] == {token}" for token in geometry.stops)
        begin = """
    selected += blockIdx.x;
    scores += blockIdx.x * Vocabulary;
    sequence += blockIdx.x * Context;
    positions += 2 * blockIdx.x;
    long long next = positions[1] + 1;
    progress += 5 * blockIdx.x;
    if (!next) {
        if (!threadIdx.x) *selected = -1;
        return;
    }"""
        end = f"""
        positions[1] = progress[0] = ({stops} || next >= progress[2]) ? -1 : next;"""
    select_token = """
    int lane = threadIdx.x;
    __shared__ int best[256];
    int token = lane;
    float maximum = scores[lane];
    for (int index = lane + 256; index < Vocabulary; index += 256) {
        float value = scores[index];
        if (value > maximum) {
            maximum = value;
            token = index;
        }
    }
    best[lane] = token;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (lane < stride) {
            int left = best[lane], right = best[lane + stride];
            float a = scores[left], b = scores[right];
            if (a < b || (a == b && left > right)) best[lane] = right;
        }
        __syncthreads();
    }
    if (!lane) {
        *selected = best[0];"""
    store_token = """
        if ((unsigned long long)next < Context) sequence[next] = best[0];"""
    kernel("greedy", selection, begin + select_token + store_token + end + "\n    }")
    if lanes == 1:
        kernel(
            "verify_greedy",
            "const float *scores, long long *selected",
            """
    selected += blockIdx.x;
    scores += blockIdx.x * Vocabulary;"""
            + select_token
            + "\n    }",
        )
        kernel(
            "accept",
            "const long long *choices, long long next, long long *sequence, long long *accepted",
            f"""
    bool matching = true;
    for (int row = 0; row < {geometry.verification_rows}; ++row) {{
        if (matching && (unsigned long long)choices[row] >= Vocabulary) __trap();
        accepted[row] = matching ? choices[row] : -1;
        if (!matching || next + row == Context) continue;
        if (row + 1 < {geometry.verification_rows}) matching = sequence[next + row] == choices[row];
        sequence[next + row] = choices[row];
    }}""",
        )
        kernel(
            "repeat",
            "long long source, long long position, long long *sequence",
            f"""
    if (source <= 0 || source > position || position > Context - {geometry.verification_rows}) __trap();
    for (int row = 1; row < {geometry.verification_rows}; ++row)
        sequence[position + row] = sequence[source + row - 1];""",
        )
    edges = """
    auto edge = [&](long long value) -> long long {
        if ((unsigned long long)node >= size) __trap();
        long long count = rules[node];
        if ((unsigned long long)count > (size - node - 1) / 3) __trap();
        long long left = 0, right = count;
        while (left < right) {
            long long middle = (left + right) / 2;
            if (rules[node + 1 + 3 * middle] < value) left = middle + 1;
            else right = middle;
        }
        long long offset = node + 1 + 3 * left;
        return left < count && rules[offset] == value ? offset : 0;
    };"""
    root = ""
    rule_parameters = "const long long *rules, unsigned long long size, "
    if lanes > 1:
        rule_parameters += "const long long *indices, unsigned long long count, "
        root = """
    progress += 5 * row;
    if ((unsigned long long)progress[3] >= count / 3) __trap();
    long long start = indices[3 * progress[3] + 2];
    if (start < 0) return;
    if ((unsigned long long)start >= size) __trap();
    rules += start;
    size -= start;
    long long node = progress[4];"""
        kernel(
            "transition",
            rule_parameters + "const long long *tokens, long long *progress",
            """
    int row = blockIdx.x;
    if (tokens[row] < 0) return;"""
            + root
            + edges
            + """
    long long offset = edge(tokens[row]);
    if (!offset) __trap();
    progress[4] = rules[offset + 1];""",
        )
        rule_parameters += "const long long *progress"
        root = (
            """
    if (progress[5 * row] < progress[5 * row + 1] || progress[5 * row] < 0) return;"""
            + root
            + """
    long long remaining = progress[2] - progress[0];"""
        )
    else:
        rule_parameters += "long long node, long long remaining"
    for prefix in ("", "verify_") if lanes == 1 else ("",):
        inputs = rule_parameters
        prior = ""
        if prefix:
            inputs += ", const long long *sequence, long long position"
            prior = """
    for (int draft = 0; draft < row; ++draft) {
        long long offset = edge(sequence[position + draft]);
        if (!offset || rules[offset + 2] >= remaining) {
            scores[index] = -__int_as_float(0x7f800000);
            return;
        }
        node = rules[offset + 1];
        --remaining;
    }"""
        kernel(
            prefix + "constrain",
            inputs + ", float *scores",
            """
    int row = blockIdx.x / ScanBlocks;
    int token = (blockIdx.x % ScanBlocks) * 256 + threadIdx.x;
    if (token >= Vocabulary) return;
    int index = row * Vocabulary + token;"""
            + root
            + edges
            + prior
            + """
    long long offset = edge(token);
    if (!offset || rules[offset + 2] >= remaining) scores[index] = -__int_as_float(0x7f800000);""",
        )
        kernel(
            prefix + "rank",
            "const float *scores, unsigned long long *order",
            """
    using Sort = cub::BlockRadixSort<unsigned long long, 256, 4>;
    __shared__ typename Sort::TempStorage storage;
    int row = blockIdx.x / SortBlocks;
    scores += row * Vocabulary;
    order += row * Vocabulary;
    int first = ((blockIdx.x % SortBlocks) * 256 + threadIdx.x) * 4;
    unsigned long long keys[4] = {};
    for (int offset = 0; offset < 4; ++offset) {
        unsigned int token = first + offset;
        if (token >= Vocabulary) continue;
        float score = scores[token];
        if (isnan(score) || score == __int_as_float(0x7f800000)) __trap();
        unsigned int bits = __float_as_uint(score);
        unsigned int sortable = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
        keys[offset] = ((unsigned long long)sortable << 32) | ~token;
    }
    Sort(storage).SortDescending(keys);
    for (int offset = 0; offset < 4 && first + offset < Vocabulary; ++offset)
        order[first + offset] = keys[offset];""",
            "#include <cub/block/block_radix_sort.cuh>\n",
        )
        kernel(
            prefix + "merge",
            "const unsigned long long *source, long long width, long long limit, unsigned long long *order",
            """
    int row = blockIdx.x / ScanBlocks;
    source += row * Vocabulary;
    order += row * Vocabulary;
    int index = (blockIdx.x % ScanBlocks) * 256 + threadIdx.x;
    int first = index & -width;
    int offset = index - first;
    if (index >= Vocabulary || offset >= limit) return;
    unsigned long long key = source[index];
    int other = first ^ width;
    int lower = 0, upper = min(Vocabulary - other, min((int)width, (int)limit));
    while (lower < upper) {
        int center = (lower + upper) / 2;
        if (source[other + center] > key) lower = center + 1;
        else upper = center;
    }
    if (lower + offset < limit) order[min(first, other) + lower + offset] = key;""",
        )
        scan = "#include <cub/block/block_scan.cuh>\n"
        coefficients = "const long long *indices, unsigned long long index_count, const double *parameters, unsigned long long parameter_count, "
        settings = "long long limit, double temperature, double minimum"
        values = ""
        if lanes > 1:
            settings = coefficients + "const long long *progress"
            values = """
    progress += 5 * row;
    if (progress[0] < 0 || progress[0] < progress[1]) return;
    unsigned long long request = progress[3];
    if (request >= index_count / 3 || request >= parameter_count / 6) __trap();
    long long limit = indices[request * 3];
    double temperature = parameters[request * 6];
    double minimum = parameters[request * 6 + 2];
    if (temperature == 0) temperature = 1;"""
        kernel(
            prefix + "probabilities",
            "const float *scores, const unsigned long long *order, " + settings + ", double *cumulative",
            """
    using Scan = cub::BlockScan<double, 256>;
    __shared__ typename Scan::TempStorage storage;
    int row = blockIdx.x / ScanBlocks;"""
            + values
            + """
    scores += row * Vocabulary;
    order += row * Vocabulary;
    cumulative += row * ScanCapacity;
    int index = (blockIdx.x % ScanBlocks) * 256 + threadIdx.x;
    double weight = 0;
    if (index < limit) {
        float peak = scores[~(unsigned int)order[0]];
        float score = scores[~(unsigned int)order[index]];
        if (isfinite(score) && (minimum == 0 || (double)score - peak >= log(minimum) * (float)temperature))
        weight = exp((double)((score - peak) / (float)temperature));
    }
    double total;
    Scan(storage).InclusiveSum(weight, total);
    cumulative[index] = total;""",
            scan,
        )
        parameters = "const unsigned long long *order, const double *cumulative, "
        sample_values = """
    if ((unsigned long long)produced + row >= size) __trap();
    double draw = draws[produced + row];"""
        complete = (
            ""
            if prefix
            else """
    if ((unsigned long long)next < Context) sequence[next] = token;"""
        )
        if lanes == 1:
            parameters += (
                "long long limit, double mass, const double *draws, unsigned long long size, long long produced, "
            )
            if not prefix:
                parameters += "long long next, long long *sequence, "
            parameters += "long long *selected"
        else:
            parameters += (
                coefficients
                + "const double *draws, unsigned long long size, long long *sequence, long long *selected, long long *positions, long long *progress"
            )
            sample_values = """
    positions += 2 * row;
    long long next = positions[1] + 1;
    if (!next) {
        if (!threadIdx.x) selected[row] = -1;
        return;
    }
    sequence += row * Context;
    progress += 5 * row;
    unsigned long long request = progress[3];
    if (request >= index_count / 3 || request >= parameter_count / 6) __trap();
    long long limit = indices[3 * request];
    long long start = indices[3 * request + 1];
    double mass = parameters[6 * request + 1];
    long long offset = start + positions[1] - progress[1];
    if (start >= 0 && (unsigned long long)offset >= size) __trap();
    double draw = start < 0 ? 0 : draws[offset];"""
            complete += end.replace("best[0]", "token")
        kernel(
            prefix + "sample",
            parameters,
            """
    int row = blockIdx.x;
    order += row * Vocabulary;
    cumulative += row * ScanCapacity;"""
            + sample_values
            + """
    using Scan = cub::BlockScan<double, 1024>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ double offsets[1024];
    int lane = threadIdx.x;
    double prior;
    Scan(storage).ExclusiveSum(lane < ScanBlocks ? cumulative[lane * 256 + 255] : 0.0, prior);
    offsets[lane] = prior;
    __syncthreads();
    if (lane) return;
    auto prefix = [&](int index) { return offsets[index / 256] + cumulative[index]; };
    auto search = [&](int upper, double target, bool inclusive) {
        int lower = 0;
        while (lower < upper) {
        int center = (lower + upper) / 2;
        double weight = prefix(center);
        if (weight < target || (inclusive && weight == target)) lower = center + 1;
        else upper = center;
        }
        return lower;
    };
    if (!prefix(limit - 1)) {
        if (Lanes > 1 || !row) __trap();
        selected[row] = -1;
        return;
    }
    int cutoff = search(limit - 1, mass * prefix(limit - 1), false);
    int chosen = search(cutoff, draw * prefix(cutoff), true);
    long long token = ~(unsigned int)order[chosen];
    selected[row] = token;"""
            + complete,
            scan,
        )
    return definitions


def attach_draft(program):
    return (
        program.replace("    def prefill(", """    def prepare() -> (*deepx/transformer/ #state) {
        (*state)/features, (*state)/draft/cache = deepx/infer/_prepare/_initialize()
    }

    def prefill(""")
        .replace("*int64 #begin, *bool #batch", "*int64 #begin, *bool #batch, *bool #collect")
        .replace("index:int64 = *begin", "index:int64 = *begin\n        if (*collect) { *state/ = deepx/infer/prepare() }")
        .replace("*sequence, index, rows)", "*sequence, index, rows, *collect)")
        .replace("*prompt, 0, *batch)", "*prompt, 0, *batch, false)")
        .replace("*int64 #lookup, *[]int64 #grammar", "*int64 #lookup, *int64 #draft_cost, *[]int64 #grammar")
        .replace("previous:int64 = *position", "previous:int64 = *position\n            begin:int64 = index")
        .replace("end:int64 = length", "end:int64 = length\n            assist:bool, model_proposed:int64, model_accepted:int64 = deepx/model/dflash2/start(replay, *draft_cost, *limit)")
        .replace("*prompt, index, *batch)", "*prompt, index, *batch, assist)")
        .replace("                if ((replay && index + verification_rows <= end) || repeat > 0) {", """                assist, draft:bool = deepx/model/dflash2/schedule(*limit, produced, *draft_cost, model_proposed, model_accepted, repeat)
                if (draft) {
                    state/draft/, sequence, model_proposed = deepx/model/dflash2/propose((*weights)/draft/, (*weights)/embedding, (*weights)/classifier, token, index, begin)
                }
                if ((replay && index + verification_rows <= end) || repeat > 0 || draft) {""")
        .replace("sequence, index, verification_rows)", "sequence, index, verification_rows, assist)")
        .replace("sequence, index, 1)", "sequence, index, 1, assist)")
        .replace("accepted = accepted + 1", "accepted = accepted + 1\n                        if (draft) { model_accepted = model_accepted + 1 }")
    )


def examples(tokenizer):
    def chat(text):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    return {
        "paris": "The capital of France is",
        "rome": "The capital of Italy is",
        "berlin": "The capital of Germany is",
        "beijing": "中国的首都是",
        "arith": "2 + 2 =",
        "chat": chat("只回答城市名。法国的首都是哪里？"),
        "chinese": chat("中国的首都是哪里？请只回答城市名。"),
        "long": " hello" * 130 + " world",
        "limit": " hello" * 511 + " world",
    }


def high_precision_scores(network, tokens, geometry):
    import torch

    length = tokens.numel()
    half = geometry.width // 2
    columns = torch.arange(half, dtype=torch.float64, device=tokens.device)
    angles = torch.arange(length, device=tokens.device)[:, None] * network.config.rope_theta ** (-columns[None, :] / half)
    cosine, sine = angles.cos(), angles.sin()

    def project(values):
        return values.view(length, -1, geometry.width).transpose(0, 1)

    def rotary(values, scale):
        projected = project(values)
        if scale is not None:
            projected = normalize(scale, projected)
        first, second = projected.chunk(2, dim=-1)
        return torch.cat([first * cosine - second * sine, second * cosine + first * sine], dim=-1)

    def normalize(module, values):
        return (
            module.weight * values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + network.config.rms_norm_eps)
        )

    state = network.model.embed_tokens(tokens)
    mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(diagonal=1)
    for layer in network.model.layers:
        normalized = normalize(layer.input_layernorm, state)
        attention = layer.self_attn
        copies = geometry.heads // geometry.key_heads
        query = rotary(attention.q_proj(normalized), attention.q_norm if geometry.family == "qwen3" else None)
        key = rotary(
            attention.k_proj(normalized), attention.k_norm if geometry.family == "qwen3" else None
        ).repeat_interleave(copies, dim=0)
        value = project(attention.v_proj(normalized)).repeat_interleave(copies, dim=0)
        probabilities = (
            ((query @ key.transpose(-2, -1)) / math.sqrt(geometry.width))
            .masked_fill_(mask, float("-inf"))
            .softmax(dim=-1)
        )
        state = state + attention.o_proj((probabilities @ value).transpose(0, 1).reshape(length, -1))
        state = state + layer.mlp(normalize(layer.post_attention_layernorm, state))
    return network.lm_head(normalize(network.model.norm, state[-1])).cpu().numpy()


def sharded_reference(directory, quantize):
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    configuration = AutoConfig.from_pretrained(directory, local_files_only=True)
    with init_empty_weights():
        network = AutoModelForCausalLM.from_config(configuration, attn_implementation="eager")
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for shard in sorted(set(index.values())):
        with safe_open(directory / shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                tensor = tensors.get_tensor(name).float()
                if quantize and tensor.ndim == 2:
                    for blocks in tensor.view(-1, 32).split(131072):
                        scale = blocks.abs().amax(1, keepdim=True) / 127
                        normalized = blocks * scale.reciprocal().masked_fill_(scale.half() == 0, 0)
                        amplitude = normalized.abs()
                        integer = amplitude.floor()
                        integer += amplitude - integer >= 0.5
                        blocks.copy_(integer.copysign_(normalized) * scale.half().float())
                state[name] = tensor
    network.load_state_dict(state, assign=True)
    return network.eval()


def quantized_network(directory):
    geometry = geometry_for(directory)
    if geometry.sharded:
        return sharded_reference(directory, True)
    import gguf
    import torch
    from accelerate import init_empty_weights
    from transformers import Qwen3Config, Qwen3ForCausalLM

    configuration = Qwen3Config.from_pretrained(directory, local_files_only=True)
    configuration._attn_implementation = "eager"
    with init_empty_weights():
        network = Qwen3ForCausalLM(configuration)
    (path,) = directory.glob("*Q8_0.gguf")
    tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(path).tensors}
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, configuration.num_hidden_layers)
    state = {}
    for name in network.state_dict():
        if name == "lm_head.weight" and configuration.tie_word_embeddings:
            state[name] = state["model.embed_tokens.weight"]
            continue
        tensor = tensors[names.get_name(name, try_suffixes=(".weight",))]
        decoded = gguf.dequantize(tensor.data, tensor.tensor_type)
        state[name] = torch.from_numpy(decoded if decoded.flags.writeable else decoded.copy())
    network.load_state_dict(state, assign=True)
    return network.eval()


def transformer_references(directory, tokenizer, prompts, geometry):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig

    torch.backends.cuda.matmul.allow_tf32 = False
    network = (
        quantized_network(directory)
        if geometry.quantized
        else AutoModelForCausalLM.from_pretrained(
            directory, torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True
        ).eval()
    )
    network.to("cuda")
    records = {}
    with torch.inference_mode():
        for name, text in prompts.items():
            tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
            generated = []
            limit = min(12, 513 - tokens.size(1))
            state = None
            current = tokens
            for index in range(limit):
                result = network(input_ids=current, past_key_values=state, use_cache=True)
                scores = result.logits[0, -1, :]
                if index == 0:
                    first_scores = scores.cpu().numpy()
                selected = int(scores.argmax())
                generated.append(selected)
                if selected in geometry.stops:
                    break
                current = torch.tensor([[selected]], device="cuda")
                state = result.past_key_values
            record = dict(
                prompt=tokens[0].tolist(),
                generated=np.array(generated, dtype=np.int64),
                limit=limit,
                full=first_scores,
            )
            if tokens.size(1) > 128:
                state = None
                for column in tokens.split(1, dim=1):
                    output = network.model(input_ids=column, past_key_values=state, use_cache=True)
                    state = output.past_key_values
                record["sequential"] = network.lm_head(output.last_hidden_state[0, -1, :]).cpu().numpy()
            records[name] = record
            print(name, "prompt", tokens.size(1), "reference", repr(tokenizer.decode(generated)), flush=True)

        gathered = records["long"]
        options = GenerationConfig(
            do_sample=False,
            max_new_tokens=gathered["limit"],
            eos_token_id=network.generation_config.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        encoded = tokenizer(prompts["long"], return_tensors="pt", add_special_tokens=False).to("cuda")
        penalized = network.generate(**encoded, generation_config=options, repetition_penalty=1.1)
        records["penalty"] = dict(gathered, penalty=1.1, generated=penalized[0, len(gathered["prompt"]) :].cpu().numpy())
        assert not np.array_equal(gathered["generated"], records["penalty"]["generated"])
        network.cpu().double()
        for name in prompts:
            record = records[name]
            record["reference"] = high_precision_scores(network, torch.tensor(record["prompt"]), geometry)
    return records


def previous_runtime(repository, directory, prompts, records, geometry):
    import numpy as np

    if geometry.sharded:
        raise ValueError("the reference deepx-infer loader does not accept these model shards")
    executable = repository / "target/release/deepx-infer"
    with tempfile.TemporaryDirectory() as store:
        loader = (
            ("model.dflash2", store, directory, geometry.draft.directory)
            if geometry.draft
            else ("model." + geometry.loader, store, directory)
        )
        subprocess.run([sys.executable, "-B", "-m", *loader], check=True, cwd=repository, stdout=subprocess.DEVNULL)

        def configure(name, value):
            subprocess.run(
                [executable, "configure", store, "/inference/" + name, str(value)],
                check=True,
                cwd=repository,
                stdout=subprocess.DEVNULL,
            )

        if geometry.draft:
            configure("decoding/speculative_tokens", 7)
        shared = "cached" in next(iter(records.values()))
        if shared:
            configure("cache/reuse_prompt", "true")
        grammar = ""
        for name, text in prompts.items():
            record = records[name]
            if grammar != record.get("pattern", ""):
                grammar = record["pattern"]
                configure("decoding/grammar", grammar)
            if "sampling" in record:
                for key, value in {
                    **vars(record["sampling"]),
                    "top_k": record["sampling"].candidates(geometry),
                    "repetition_penalty": record["penalty"],
                }.items():
                    configure("decoding/" + key, value)
            command = [executable, "generate", store, "journal" if shared else name, str(record["limit"]), text]
            baseline = json.loads(subprocess.check_output(command, cwd=repository))
            if shared:
                assert baseline["cached"] == record["cached"], name
            np.testing.assert_array_equal(record["generated"], baseline["tokens"], err_msg=name)
            assert baseline["prompt_tokens"] == len(record["prompt"])
        if "penalty" in records:
            configure("decoding/repetition_penalty", "1.1")
            for reuse in (True, False):
                configure("cache/reuse_prompt", str(reuse).lower())
                command = [executable, "generate", store, "long", str(records["penalty"]["limit"]), prompts["long"]]
                baseline = json.loads(subprocess.check_output(command, cwd=repository, timeout=120))
                np.testing.assert_array_equal(records["penalty"]["generated"], baseline["tokens"])
                assert baseline["cached"] == (130 if reuse else 0)
        print("deepx-infer matched", sum(len(data["generated"]) for data in records.values()), "tokens", flush=True)


def place_model(library, layout_only, report=None):
    geometry = library.geometry
    subprocess.run(
        [project / "bin/rwkernellayout", library.connection, "clang", *sorted((project / "rwkernel").rglob("_*.c")), *sorted(deepx.rglob("_*.c"))],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run([project / "bin/kvlanglayout", project / "stdlib/print.kv", library.connection],
                   check=True, stdout=subprocess.DEVNULL)
    operations = decoder_operations(geometry)
    implementations = decoder_definitions(geometry, operations)
    groups = [operations]
    if geometry.draft:
        draft = draft_operations(geometry)
        implementations.extend(draft_definitions(geometry, draft))
        groups.append(draft)
    register_cuda_sources(library.connection, implementations, report)
    subprocess.run(
        [project / "bin/kvlanglayout", "/dev/stdin", library.connection],
        input=geometry.specialize(),
        text=True,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=report,
    )
    command = [project / "bin/rwkernelcuda", "check" if layout_only else "publish", library.connection]
    for group in groups:
        for name, operation in group.items():
            path = "/lib/" + operation.path(name)
            command.extend([path, f"--launch={operation.blocks},1,1,{operation.threads},1,1,0"])
    subprocess.run(command, check=True, stdout=report)


def device_activities(trace):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(trace)) as data:
        transfers = data.execute("SELECT copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start").fetchall()
        records = data.execute(
            "SELECT s.value, count(*), sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL k "
            "JOIN StringTable s ON k.name = s._id_ GROUP BY s.value"
        ).fetchall()
        assert data.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY2").fetchone() == (0,)
    return transfers, {name: count for name, count, _ in records}, {name: elapsed for name, _, elapsed in records}


def verify_feedforward(geometry, activities, durations, passes, rows):
    calls = geometry.layers * passes
    operators = ("_feedforward_norm", "_silu_product", "_feedforward_residual")
    assert all(activities[name] == calls for name in operators), activities
    elapsed = sum(durations[name] for name in operators)
    intermediate = (geometry.hidden + geometry.intermediate) * rows * geometry.layers * 4
    print(f"feed_forward calls {calls}, launches {sum(activities[name] for name in operators)}, "
          f"logical intermediate read + write {2 * intermediate} bytes, device {elapsed / 1e6:.3f} ms")


def verify_transfers(library, name, trace, reads, identifier):
    transfers, activities, durations = device_activities(trace)
    upload, download = 1, 2
    if name == "upload":
        import numpy as np

        sizes = [
            math.prod(library.geometry.shapes[role]) * np.dtype(library.geometry.element(role)).itemsize
            for role in library.geometry.parameters
        ]
        if library.geometry.draft:
            sizes.extend(2 * math.prod(shape) for shape in library.geometry.draft.shapes.values())
        assert transfers == [(upload, size) for size in sizes], transfers
    elif name == "fork":
        assert activities == {"_fork": 1} and not transfers, (activities, transfers)
    else:
        prompt_size = read_key(library.handle, reads[len(library.geometry.bindings())], "int64").nbytes
        lanes = library.geometry.lanes
        samples = activities.get("_sample", 0)
        verified_samples = activities.get("_verify_sample", 0)
        greedy = activities.get("_greedy", 0) + samples
        for prefix, count in (("_", samples), ("_verify_", verified_samples)):
            if count:
                assert activities[prefix + "rank"] == activities[prefix + "probabilities"] == count
                assert activities[prefix + "merge"] == 8 * count + (activities.get("_choose", 0) if prefix == "_" else 0)
        verification = activities.get("_verify_greedy", 0) + verified_samples
        assert greedy + verification > 0
        if lanes == 1:
            frame = stack_path(identifier)
            prompt_size = 8 * read_key(library.handle, frame + "end", "int64").item()
            assert activities.get("_verify_scores", 0) == verification + activities.get("_choose", 0)
            assert activities.get("_accept", 0) == verification
            if read_key(library.handle, frame + "replay", "bool").item():
                assert not {"_embedding", "_remember", "_attention", "_project", "_fusion"}.intersection(activities)
            prefix = reads[len(library.geometry.bindings())].removesuffix("prompt")
            if not verification and not read_key(library.handle, prefix + "verify", "bool").item():
                width = 32 if read_key(library.handle, prefix + "batch", "bool").item() else 1
                length = prompt_size // 8 - read_key(library.handle, prefix + "reused", "int64").item()
                passes = (length + width - 1) // width + greedy - 1
                assert activities["_embedding"] == activities["_remember"] == passes, (length, greedy, passes)
                verify_feedforward(library.geometry, activities, durations, passes, length + greedy - 1)
        headers = activities["_prefix"] if lanes > 1 else 0
        assert transfers[0] == (upload, prompt_size)
        uploads = []
        if lanes > 1:
            path = reads[-1]
            if samples or activities.get("_penalize"):
                uploads.append(read_key(library.handle, path + "parameters", "float64").nbytes)
            if samples or activities.get("_constrain"):
                uploads.append(read_key(library.handle, path + "indices", "int64").nbytes)
            if activities.get("_constrain"):
                assert activities["_constrain"] == activities["_transition"] == greedy
                uploads.append(read_key(library.handle, path + "grammar", "int64").nbytes)
            if samples:
                uploads.append(read_key(library.handle, path + "draws", "float64").nbytes)
            uploads.extend([lanes * 24] * headers)
        else:
            if activities.get("_constrain", 0) + activities.get("_verify_constrain", 0):
                assert (
                    activities.get("_constrain", 0) == greedy and activities.get("_verify_constrain", 0) == verification
                )
                uploads.append(read_key(library.handle, reads[-1], "int64").nbytes)
            if samples or verified_samples:
                uploads.append(
                    read_key(library.handle, reads[len(library.geometry.bindings()) + 2] + "draws", "float64").nbytes
                )
        assert [size for kind, size in transfers[1:] if kind == upload] == uploads
        expected = [library.geometry.verification_rows * 8] * verification + [lanes * 8] * (greedy + headers)
        assert sorted(size for kind, size in transfers if kind == download) == sorted(expected)
        assert len(transfers) == 1 + len(uploads) + len(expected), transfers
    print(
        name,
        "launches",
        sum(activities.values()),
        "transformer calls",
        activities.get("_embedding", 0) - activities.get("_choose", 0),
        "transfers",
        len(transfers),
        "uploaded",
        sum(size for kind, size in transfers if kind == upload),
        "downloaded",
        sum(size for kind, size in transfers if kind == download),
        flush=True,
    )


def read_key(handle, key, dtype):
    import numpy as np
    from tutorial.cuda import test

    path = key.encode()
    address = test.address_of(handle, path, len(path), None, test.text_strict)
    size = ctypes.c_uint64.from_address(address).value
    return np.frombuffer(ctypes.string_at(address + test.header_size, size), dtype=dtype)


def free_key(handle, key):
    from tutorial.cuda import test

    path = key.encode()
    check(test.space.kvspaceFree(handle, path, len(path), None, test.text_strict), key)


def execute_process(command, observe):
    if observe is None:
        return subprocess.run(command, capture_output=True, text=True, timeout=240)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            index, token = map(int, line.split())
            observe(index, token)
        diagnostics = process.stderr.read()
    return subprocess.CompletedProcess(command, process.returncode, "", diagnostics)


@cache
def runtime_engine():
    from tutorial.cuda import test

    engine = ctypes.CDLL(str(project / f"lib/libruntimec3.{test.extension}"))
    test.space.kvspaceKeyEncode.argtypes = (
        test.pointer,
        test.length,
        test.pointer,
        ctypes.c_int,
        test.pointer,
        test.length,
        test.pointer,
    )
    engine.createvthreadbound.argtypes = (
        ctypes.POINTER(Runtime),
        ctypes.c_char_p,
        ctypes.POINTER(test.ByteSlice),
        ctypes.c_uint16,
        ctypes.POINTER(test.ByteSlice),
        ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_uint64),
    )
    for operation in (engine.yieldvthread, engine.claimvthread, engine.destroyvthread):
        operation.argtypes = (ctypes.POINTER(Runtime), ctypes.c_uint64)
    return engine


def bound_thread(library, entry, reads, writes):
    from tutorial.cuda import test

    engine = runtime_engine()
    runtime = Runtime(library.handle)
    identifier = ctypes.c_uint64()

    def bind(keys):
        paths = (test.ByteSlice * len(keys))()
        for index, name in enumerate(keys):
            text = name.encode()
            encoded = ctypes.create_string_buffer(4096)
            size = test.length()
            check(
                test.space.kvspaceKeyEncode(
                    text, len(text), None, test.text_strict, encoded, len(encoded), ctypes.byref(size)
                ),
                name,
            )
            paths[index] = test.ByteSlice(ctypes.cast(encoded, test.pointer), size.value)
        return paths

    check(
        engine.createvthreadbound(
            ctypes.byref(runtime),
            entry.encode(),
            bind(reads),
            len(reads),
            bind(writes),
            len(writes),
            ctypes.byref(identifier),
        ),
        entry,
    )
    check(engine.yieldvthread(ctypes.byref(runtime), identifier), "yieldvthread")
    return str(identifier.value)


def release_thread(library, identifier):
    engine = runtime_engine()
    runtime = Runtime(library.handle)
    check(engine.claimvthread(ctypes.byref(runtime), int(identifier)), "claimvthread")
    check(engine.destroyvthread(ctypes.byref(runtime), int(identifier)), "destroyvthread")


def start(library, name, reads, writes, steps=0, profiler=None, observe=None):
    from tutorial.cuda import test

    entry = name if "/" in name else library.geometry.inference + "/" + name
    name = entry.rsplit("/", 1)[-1]
    started = time.perf_counter()
    if library.submit is not None and not steps and not profiler:
        identifier = bound_thread(library, entry, reads, writes)
        try:
            for line in library.submit(identifier):
                if not observe:
                    raise RuntimeError(f"unexpected output from {name}: {line!r}")
                observe(*map(int, line.split()))
        except OSError:
            if thread_state(library, identifier) == "error":
                release_thread(library, identifier)
            raise
    else:
        from contextlib import nullcontext

        command = [test.runner, "run", library.connection, "/lib/" + entry]
        command.extend("--read=" + key for key in reads)
        command.extend("--write=" + key for key in writes)
        if steps:
            command.append(f"--pauseafterinstructions={steps}")
        with tempfile.NamedTemporaryFile() if profiler else nullcontext() as trace:
            if profiler:
                command = [profiler, "--force-overwrite", "--export-profile", trace.name, *command]
            result = execute_process(command, observe)
            created = re.search(r"^vid=(\d+)$", result.stderr, re.M)
            if result.returncode:
                if created:
                    release_thread(library, created[1])
                raise RuntimeError(f"{name}: {result.returncode} {result.stdout} {result.stderr[-1300:]}")
            identifier = created[1]
            if profiler:
                verify_transfers(library, name, trace.name, reads, identifier)
    elapsed = time.perf_counter() - started
    if name != "generate":
        release_thread(library, identifier)
    return identifier, elapsed


def upload_weights(library, profiler=None):
    roles = library.geometry.uploads
    sources = ["/source/"]
    destinations = library.geometry.bindings()
    start(library, f"deepx/model/{library.geometry.family}/upload", sources, destinations, profiler=profiler)
    scalar_input(library.handle, "/weights/ready", len(roles))


def prepare_weights(library, directory, profiler):
    from tutorial.cuda import test

    pack_weights(library, directory)
    upload_weights(library, profiler)
    allocations = {}
    for role in library.geometry.uploads:
        source = "/source/" + role
        path = "/weights/" + role
        free_key(library.handle, source)
        allocations[role] = test.device_resource(
            library.handle, path.encode(), None, library.geometry.uploads[role].encode()
        )[0]
    return allocations


def release_weights(library, allocations):
    from tutorial.cuda import test

    free_key(library.handle, "/weights/ready")
    for role, identity in allocations.items():
        path = "/weights/" + role
        assert (
            test.device_resource(library.handle, path.encode(), None, library.geometry.uploads[role].encode())[0]
            == identity
        )
        free_key(library.handle, path)
        test.verify_released(library.handle, identity)


def write_input(handle, key, values):
    import numpy as np

    array = allocate(handle, key, f"[{len(values)}]int64", np.int64, len(values))
    array[:] = values


def scalar_input(handle, key, value, datatype="int64"):
    allocate(handle, key, datatype, datatype, 1)[0] = value


def session_allocations(library, prefix):
    from tutorial.cuda import test

    fields = {"cache": library.geometry.cache}
    if library.geometry.lanes == 1:
        fields["representations"] = library.geometry.representations
    return tuple(
        test.device_resource(library.handle, (prefix + field).encode(), None, kind.encode())[0]
        for field, kind in fields.items()
    )


def initialize_session(library, prefix):
    state = session_keys(prefix) if library.geometry.lanes == 1 else [prefix + "cache"]
    start(library, "initialize", [], state)
    if library.geometry.lanes == 1:
        assert read_key(library.handle, prefix + "position", "int64")[0] == 0
    return session_allocations(library, prefix)


def batch_sampling(library, prefix, policies):
    import numpy as np

    handle = library.handle
    path = prefix + "policies/"
    allocate(handle, path, "/lib/deepx/infer/BatchSampling/", np.uint8, 0)
    parameters = []
    indices = []
    grammar = []
    draws = []
    maximum = 1
    penalize = False
    for method, penalty, count, rules in policies:
        penalize |= bool(penalty != 1 or method.presence_penalty or method.frequency_penalty)
        parameters.extend(
            (method.temperature, method.top_p, method.min_p, penalty, method.presence_penalty, method.frequency_penalty)
        )
        candidates = method.candidates(library.geometry) if method.temperature else 1
        maximum = max(maximum, candidates)
        indices.extend((candidates, len(draws) if method.temperature else -1, len(grammar) if rules[0] else -1))
        if method.temperature:
            draws.extend(sample_draws(method.seed, count))
        if rules[0]:
            grammar.extend(rules)
    for name, flag in [("penalize", penalize), ("constrained", bool(grammar)), ("sample", bool(draws))]:
        allocate(handle, path + name, "bool", np.bool_, 1)[0] = flag
    scalar_input(handle, path + "maximum", maximum)
    if penalize or draws:
        allocate(handle, path + "parameters", f"[{len(parameters)}]float64", np.float64, len(parameters))[:] = parameters
    if grammar or draws:
        write_input(handle, path + "indices", indices)
    if grammar:
        write_input(handle, path + "grammar", grammar)
    if draws:
        allocate(handle, path + "draws", f"[{len(draws)}]float64", np.float64, len(draws))[:] = draws


def batch_bindings(library, prefix, prompts, limits, penalty=1.0, capacity=None, policies=None):
    import numpy as np

    geometry = library.geometry
    if not prompts or len(prompts) != len(limits):
        raise ValueError("each request needs a prompt and a limit")
    requests = np.asarray([[len(prompt), limit] for prompt, limit in zip(prompts, limits)], dtype=np.int64)
    write_input(library.handle, prefix + "prompt", np.concatenate(prompts))
    write_input(library.handle, prefix + "requests", requests.flatten())
    write_input(library.handle, prefix + "counts", np.zeros(len(prompts), dtype=np.int64))
    if policies is None:
        policies = [(Sampling(), penalty, count, (0,)) for count in limits]
    if [p[2] for p in policies] != list(limits):
        raise ValueError("expected one sampling policy per request")
    batch_sampling(library, prefix, policies)
    count = len(prompts) * max(limits) if capacity is None else capacity
    write_input(library.handle, prefix + "output", np.zeros(count, dtype=np.int64))
    reads = geometry.bindings() + [prefix + name for name in ("prompt", "requests", "policies/")]
    writes = [prefix + name for name in ("cache", "output", "counts")]
    return reads, writes


def batch_tokens(library, prefix):
    counts = read_key(library.handle, prefix + "counts", "int64")
    if min(counts) < 0:
        raise ValueError("invalid batch or output capacity")
    outputs = read_key(library.handle, prefix + "output", "int64").reshape(-1, len(counts))
    return [outputs[:count, index].copy() for index, count in enumerate(counts)]


def batch_timing(library, identifier):
    frame = stack_path(identifier)
    started, first, finished = (
        read_key(library.handle, frame + key, "int64").item() for key in ("started", "first", "finished")
    )
    return dict(first_ms=(first - started) / 1e6, generate_ms=(finished - started) / 1e6)


def session_keys(prefix):
    return [prefix + name for name in ("cache", "history", "position", "representations")]


@cache
def grammar_vocabulary(directory, stops):
    from collections import defaultdict
    from outlines_core import Vocabulary
    from tokenizers import Tokenizer, decoders
    from tokenizers.pre_tokenizers import ByteLevel

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    if not isinstance(tokenizer.decoder, decoders.ByteLevel):
        raise ValueError("grammar requires a byte-level tokenizer")
    alphabet = set(ByteLevel.alphabet())
    codes = {}
    extra = 256
    for byte in range(256):
        if chr(byte) in alphabet:
            codes[chr(byte)] = byte
        else:
            codes[chr(extra)] = byte
            extra += 1
    vocabulary = defaultdict(list)
    added = tokenizer.get_added_tokens_decoder()
    size = geometry_for(directory).vocabulary
    for word, identifier in tokenizer.get_vocab().items():
        if not word or identifier in stops or (identifier in added and added[identifier].special):
            continue
        if not 0 <= identifier < size:
            raise ValueError("token outside model vocabulary")
        data = bytes(map(codes.__getitem__, word)) if all(c in codes for c in word) else word.encode()
        vocabulary[data].append(identifier)
    return Vocabulary(stops[0], dict(vocabulary))


@lru_cache(maxsize=1)
def grammar_graph(directory, stops, pattern):
    from collections import defaultdict, deque
    from outlines_core import Index

    machine = Index(pattern.removeprefix("^"), grammar_vocabulary(directory, stops))
    initial = machine.get_initial_state()
    accepting = machine.get_final_states()
    transitions = machine.get_transitions()
    predecessors = defaultdict(set)
    for state, edges in transitions.items():
        for destination in edges.values():
            predecessors[destination].add(state)
        if state in accepting:
            edges.update({token: state for token in stops})
    minimum = {state: 0 for state in accepting}
    pending = deque(accepting)
    while pending:
        target = pending.popleft()
        for state in predecessors[target]:
            if state not in minimum:
                minimum[state] = minimum[target] + 1
                pending.append(state)
    if initial not in minimum:
        raise ValueError("grammar accepts no token sequence")
    offsets = {}
    table = []
    for state in [initial, *sorted(set(minimum) - {initial})]:
        offsets[state] = len(table)
        edges = [(token, next_state) for token, next_state in transitions[state].items() if next_state in minimum]
        table.append(len(edges))
        for token, destination in sorted(edges):
            table.extend([token, destination, minimum[destination]])
    for start in offsets.values():
        for mark in range(start + 2, start + 1 + 3 * table[start], 3):
            table[mark] = offsets[table[mark]]
    return minimum[initial], table


def grammar_rules(directory, stops, pattern, limit):
    if not pattern:
        return (0,)
    required, graph = grammar_graph(directory, stops, pattern)
    if required > limit:
        raise ValueError(f"grammar needs at least {required} tokens")
    return graph


def sample_draws(seed, count):
    from randomgen import ChaCha

    key = 0
    for index in range(8):
        seed = (6364136223846793005 * seed + 11634580027462260723) % (1 << 64)
        value = (((seed >> 18) ^ seed) >> 27) & 0xFFFFFFFF
        rotation = seed >> 59
        part = ((value >> rotation) | (value << (32 - rotation))) & 0xFFFFFFFF
        key |= part << (32 * index)
    return (ChaCha(key=key, rounds=12).random_raw(count) >> 11) * 2.0**-53


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0
    top_k: Optional[int] = None
    top_p: float = 1.0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int = 0

    def __post_init__(self):
        if (
            type(self.seed) is not int
            or (self.top_k is not None and type(self.top_k) is not int)
            or any(type(number) not in (int, float) for name, number in vars(self).items() if name != "top_k")
        ):
            raise ValueError("sampling requires numbers and integer top_k and seed")
        if not (self.temperature == 0 or 1.1754943508222875e-38 <= self.temperature <= 3.4028234663852886e38):
            raise ValueError("temperature must be zero or a positive normal float32")
        if (self.top_k is not None and self.top_k <= 0) or not (0 < self.top_p <= 1 and 0 <= self.min_p <= 1):
            raise ValueError("expected positive top-k, top-p in (0,1] and min-p in [0,1]")
        if not (-2 <= self.presence_penalty <= 2 and -2 <= self.frequency_penalty <= 2):
            raise ValueError("presence and frequency penalties must be in [-2,2]")
        if not 0 <= self.seed < 2**64:
            raise ValueError("expected an unsigned 64-bit seed")

    def candidates(self, geometry):
        count = geometry.vocabulary if self.top_k is None else self.top_k
        if count > geometry.vocabulary:
            raise ValueError(f"top-k exceeds vocabulary of {geometry.vocabulary}")
        return count

    def write(self, library, path, limit, repetition):
        import numpy as np

        geometry = library.geometry
        allocate(library.handle, path, "/lib/deepx/infer/Sampling/", np.uint8, 0)
        scalar_input(library.handle, path + "top_k", self.candidates(geometry))
        parameters = dict(
            temperature=self.temperature,
            top_p=self.top_p,
            min_p=self.min_p,
            repetition=repetition,
            presence=self.presence_penalty,
            frequency=self.frequency_penalty,
        )
        for name, value in parameters.items():
            allocate(library.handle, path + name, "float64", np.float64, 1)[0] = value
        if self.temperature > 0:
            values = allocate(library.handle, path + "draws", f"[{limit}]float64", np.float64, limit)
            values[:] = sample_draws(self.seed, limit)


def request_keys(
    library,
    prefix,
    prompt,
    count,
    capacity,
    penalty,
    reuse,
    batch,
    stream=False,
    verify_history=False,
    sampling=Sampling(),
    grammar=(0,),
    lookup=0,
    draft_cost=1,
):
    import numpy as np

    write_input(library.handle, prefix + "prompt", prompt)
    scalar_input(library.handle, prefix + "limit", count)
    write_input(
        library.handle, prefix + "output", np.zeros(max(count, 1) if capacity is None else capacity, dtype=np.int64)
    )
    sampling.write(library, prefix + "sampling/", count, penalty)
    write_input(library.handle, prefix + "grammar", grammar)
    scalar_input(library.handle, prefix + "lookup", lookup)
    allocate(library.handle, prefix + "reuse", "bool", np.bool_, 1)[0] = reuse
    allocate(library.handle, prefix + "batch", "bool", np.bool_, 1)[0] = batch
    allocate(library.handle, prefix + "stream", "bool", np.bool_, 1)[0] = stream
    allocate(library.handle, prefix + "verify", "bool", np.bool_, 1)[0] = verify_history
    reads = library.geometry.bindings() + [
        prefix + name
        for name in ("prompt", "limit", "sampling/", "reuse", "batch", "stream", "verify", "lookup", "grammar")
    ]
    if library.geometry.draft:
        scalar_input(library.handle, prefix + "draft_cost", draft_cost)
        reads.insert(-1, prefix + "draft_cost")
    writes = session_keys(prefix) + [prefix + "output", prefix + "count", prefix + "reused"]
    return reads, writes


def decoding_statistics(library, identifier):
    frame = stack_path(identifier)
    keys = ["iterations", "proposed", "accepted", "repeated"]
    if library.geometry.draft:
        keys.extend(["model_proposed", "model_accepted"])
    return {name: read_key(library.handle, frame + name, "int64").item() for name in keys}


def generate(
    library,
    prefix,
    prompt,
    count,
    steps=0,
    capacity=None,
    profiler=None,
    penalty=1.0,
    reuse=True,
    batch=True,
    verify_history=False,
    sampling=Sampling(),
    grammar=(0,),
    lookup=0,
    draft_cost=1,
    statistics=None,
):
    import numpy as np
    from tutorial.cuda import test

    reads, writes = request_keys(
        library,
        prefix,
        prompt,
        count,
        capacity,
        penalty,
        reuse,
        batch,
        verify_history=verify_history,
        sampling=sampling,
        grammar=grammar,
        lookup=lookup,
        draft_cost=draft_cost,
    )
    identifier, elapsed = start(library, "generate", reads, writes, steps=steps, profiler=profiler)
    if steps:
        frame = stack_path(identifier, 4)
        while thread_state(library, identifier) == "paused":
            stack, row = thread_position(library, identifier)
            if stack >= 4 and (stack > 4 or row > 2):
                layer = read_key(library.handle, frame + "layer", "int64").item()
                if 0 < layer < library.geometry.layers:
                    break
            subprocess.run(
                [test.runner, "resume", library.connection, identifier, "--pauseafterinstructions=64"],
                capture_output=True,
                check=True,
                timeout=60,
            )
        else:
            raise AssertionError("prefill did not pause inside a transformer layer")
        temporary = test.device_resource(
            library.handle,
            (stack_path(identifier) + "state/hidden").encode(),
            None,
            library.geometry.activations["hidden"].encode(),
        )[0]
        print("paused", identifier, "layer", layer, "stack", stack, "row", row, "steps", steps, flush=True)
        start_resume = time.perf_counter()
        resumed = subprocess.run(
            [test.runner, "resume", library.connection, identifier], capture_output=True, text=True, timeout=120
        )
        if resumed.returncode:
            raise RuntimeError(resumed.stderr)
        elapsed += time.perf_counter() - start_resume
        test.verify_released(library.handle, temporary)
    produced = read_key(library.handle, prefix + "count", "int64").item()
    cached = read_key(library.handle, prefix + "reused", "int64").item()
    if produced < 0:
        release_thread(library, identifier)
        raise ValueError("invalid prompt or output capacity")
    tokens = read_key(library.handle, prefix + "output", "int64")[:produced]
    history = read_key(library.handle, prefix + "history", "int64")
    length = read_key(library.handle, prefix + "position", "int64").item()
    assert length == len(prompt) + produced - 1, (length, len(prompt), produced)
    np.testing.assert_array_equal(history[:length], np.concatenate((prompt, tokens[:-1])))
    if not steps and not profiler:
        frame = stack_path(identifier)
        started, first, finished = [
            read_key(library.handle, frame + name, "int64").item() for name in ("started", "first", "finished")
        ]
        rate = (produced - 1) * 1e9 / (finished - first) if produced > 1 else 0
        print(
            "TIME",
            len(prompt),
            produced,
            round((first - started) / 1e6, 3),
            round(rate, 2),
            round(elapsed * 1000, 3),
            flush=True,
        )
    if statistics is not None:
        statistics.update(decoding_statistics(library, identifier))
    release_thread(library, identifier)
    return tokens, cached, elapsed


def fork_session(library, source, destination, length=None, profiler=None):
    reads = session_keys(source)
    if length is not None:
        reads[2] = destination + "matched"
        scalar_input(library.handle, reads[2], length)
    start(library, "fork", reads, session_keys(destination), profiler=profiler)
    if length is not None:
        free_key(library.handle, reads[2])
    return session_allocations(library, destination)


def drop_session(handle, prefix, allocations=()):
    from tutorial.cuda import test

    path = prefix.encode()
    check(test.space.kvspaceDeleteTree(handle, path, len(path), None, test.text_strict), prefix)
    for allocation in allocations:
        test.verify_released(handle, allocation)


def compare_session(library, reference, name, prefix, expected_reuse=0, steps=0, profiler=None, reuse=True, batch=True):
    import numpy as np

    prompt = reference["prompt"]
    expected = reference["generated"]
    tokens, reused, elapsed = generate(
        library,
        prefix,
        prompt,
        reference["limit"],
        steps=steps,
        profiler=profiler,
        penalty=reference.get("penalty", 1.0),
        reuse=reuse,
        batch=batch,
    )
    np.testing.assert_array_equal(tokens, expected)
    assert reused == expected_reuse, (reused, expected_reuse)
    print(
        "matched",
        name,
        "prompt",
        len(prompt),
        "tokens",
        len(tokens),
        "reused",
        reused,
        "wall",
        round(elapsed, 4),
        flush=True,
    )
    return elapsed


def inspect_scores(library, prefix, prompt, batch):
    import numpy as np

    write_input(library.handle, prefix + "prompt", prompt)
    allocate(library.handle, prefix + "batch", "bool", np.bool_, 1)[0] = batch
    start(
        library,
        "inspect",
        library.geometry.bindings() + [prefix + "prompt", prefix + "batch"],
        [prefix + "cache", prefix + "representations", prefix + "scores"],
    )
    return read_key(library.handle, prefix + "scores", "float32")


def compare_scores(library, reference, prefix):
    import numpy as np

    allocation = initialize_session(library, prefix)
    scores = inspect_scores(library, prefix, reference["prompt"], True)
    expected = reference["reference"]
    assert scores.size == library.geometry.vocabulary
    difference = np.abs(scores - expected)
    print(
        "FP64 reference",
        prefix,
        "max",
        float(difference.max()),
        "mean",
        float(difference.mean()),
        "choice",
        int(scores.argmax()),
        flush=True,
    )
    np.testing.assert_allclose(scores, expected, rtol=3e-5, atol=2e-4)
    assert scores.argmax() == expected.argmax() == reference["generated"][0]
    if "sequential" in reference:
        np.testing.assert_allclose(scores, reference["sequential"], rtol=3e-5, atol=2e-4)
    full = reference["full"]
    difference_full = np.abs(scores - full)
    mismatch = int((~np.isclose(scores, full, rtol=3e-5, atol=2e-4)).sum())
    print("full prompt FP32", float(difference_full.max()), "outside tolerance", mismatch, flush=True)
    drop_session(library.handle, prefix, allocation)
    return float(difference.max())


def verify_limits(library, reference):
    prefix = "/invalid/"
    allocation = initialize_session(library, prefix)
    for tokens, quantity, capacity in (
        ([], 1, 1),
        ([0], 0, 1),
        ([-1], 1, 1),
        ([library.geometry.vocabulary], 1, 1),
        ([3], 2, 1),
        ([10] * library.geometry.context, 2, 2),
    ):
        try:
            generate(library, prefix, tokens, quantity, capacity=capacity)
        except ValueError as error:
            assert str(error) == "invalid prompt or output capacity"
        else:
            raise AssertionError("invalid input accepted")
        assert read_key(library.handle, prefix + "position", "int64").item() == 0
    compare_session(library, reference, "valid after rejected inputs", prefix)
    drop_session(library.handle, prefix, allocation)
    print("invalid input checked", flush=True)


def snapshot(library, prefix):
    start(library, "inspect_cache", [prefix + "cache"], [prefix + "snapshot"])
    data = read_key(library.handle, prefix + "snapshot", "uint32")
    free_key(library.handle, prefix + "snapshot")
    return data.reshape(-1, library.geometry.context, library.geometry.keys)


def verify_history(library, references, profiler):
    import numpy as np
    from tutorial.cuda import test

    prefix = "/verification/"
    geometry = library.geometry
    allocation = initialize_session(library, prefix)
    scores = geometry.verification_rows

    def replay(prompt, limit, expected, penalty=1.0, trace=None, steps=0):
        reads, writes = request_keys(library, prefix, prompt, limit, None, penalty, True, True, verify_history=True)
        identifier, _ = start(library, "generate", reads, writes, steps=steps, profiler=trace)
        frame = stack_path(identifier)
        if steps:
            while thread_state(library, identifier) == "paused":
                stack, row = thread_position(library, identifier)
                if stack == 1 and row > 10:
                    try:
                        if read_key(library.handle, frame + "iterations", "int64").item() >= 1:
                            break
                    except FileNotFoundError:
                        pass
                subprocess.run(
                    [test.runner, "resume", library.connection, identifier, "--pauseafterinstructions=48"],
                    capture_output=True,
                    check=True,
                    timeout=60,
                )
            else:
                raise AssertionError("verification did not pause during replay")
            temporary = test.device_resource(
                library.handle, (frame + "sequence").encode(), None, geometry.sequence.encode()
            )[0]
            subprocess.run([test.runner, "resume", library.connection, identifier], check=True, timeout=90)
            test.verify_released(library.handle, temporary)
        assert thread_state(library, identifier) == "done"
        produced = read_key(library.handle, prefix + "count", "int64").item()
        actual = read_key(library.handle, prefix + "output", "int64")[:produced]
        np.testing.assert_array_equal(actual, expected)
        valid = len(prompt) + produced - 1
        assert read_key(library.handle, prefix + "position", "int64").item() == valid
        history = read_key(library.handle, prefix + "history", "int64")[:valid]
        np.testing.assert_array_equal(history, np.concatenate((prompt, expected[:-1])))
        iterations, proposed, accepted = [
            read_key(library.handle, frame + key, "int64").item() for key in ("iterations", "proposed", "accepted")
        ]
        assert iterations + accepted == produced or actual[-1] in geometry.stops
        assert 0 <= accepted <= proposed
        release_thread(library, identifier)
        return iterations, proposed, accepted

    record = references["paris"]
    prompt = list(record["prompt"])
    expected = record["generated"]
    assert len(expected) >= scores
    limit = len(expected)
    assert replay(prompt, limit, expected) == (limit, 0, 0)
    valid = len(prompt) + limit - 1
    baseline = snapshot(library, prefix)[:, :valid].copy()
    matched = replay(prompt, limit, expected, trace=profiler)
    assert matched[0] < limit and matched[1] == matched[2] > 0
    np.testing.assert_array_equal(snapshot(library, prefix)[:, :valid], baseline)
    assert replay(prompt, limit, expected, steps=100) == matched
    for accepted in range(scores - 1):
        different = (int(expected[accepted]) + 1) % geometry.vocabulary
        wrong = prompt + expected[:accepted].tolist() + [different] * (scores - accepted + 2)
        generate(library, prefix, wrong, 1, reuse=False)
        rejected = replay(prompt, limit, expected)
        assert rejected == (limit - accepted, scores - 1, accepted), rejected
        np.testing.assert_array_equal(snapshot(library, prefix)[:, :valid], baseline)
        assert replay(prompt, limit, expected) == matched
    assert replay(prompt, scores + 1, expected[: scores + 1], trace=profiler) == (2, scores - 1, scores - 1)
    assert replay(prompt, scores - 1, expected[: scores - 1], trace=profiler) == (scores - 1, 0, 0)
    assert replay(prompt, 1, expected[:1]) == (1, 0, 0)
    for case in ["long", "chat", "limit"]:
        item = references[case]
        prompt = list(item["prompt"])
        result = item["generated"]
        count = min(12, geometry.context + 1 - len(prompt))
        actual, _, _ = generate(library, prefix, prompt, count, reuse=False)
        np.testing.assert_array_equal(actual, result)
        replay(prompt, count, result)
        if result[-1] in geometry.stops and len(prompt) + len(result) + scores <= geometry.context:
            generate(library, prefix, prompt + result.tolist() + [42] * scores, 1, reuse=False)
            replay(prompt, count, result)
        if case == "long":
            tokens, _, _ = generate(library, prefix, prompt, count, penalty=1.1, reuse=False)
            replay(prompt, count, tokens, penalty=1.1)
    drop_session(library.handle, prefix, allocation)
    print(
        "verified session proposal replay",
        matched,
        "mismatch at every draft position, resume, stopping and cache identity",
        flush=True,
    )


def verify_chunks(library, profiler):
    import numpy as np

    scalar, block = "/one/", "/block/"
    first = initialize_session(library, scalar)
    second = initialize_session(library, block)
    generator = np.random.default_rng(676)
    lengths = [*range(1, 33), 33, 63, 64, 65, 127, 128, 129, 255, 511, 512]
    for length in lengths:
        prompt = generator.integers(1, 151643, length, dtype=np.int64)
        expected = inspect_scores(library, scalar, prompt, False)
        actual = inspect_scores(library, block, prompt, True)
        np.testing.assert_array_equal(expected.view(np.uint32), actual.view(np.uint32))
        np.testing.assert_array_equal(snapshot(library, scalar), snapshot(library, block))
        if profiler and length in (31, 32, 33):
            tokens, _, _ = generate(library, block, prompt, 1, reuse=False, profiler=profiler)
            assert tokens[0] == np.argmax(expected)
    drop_session(library.handle, scalar, first)
    drop_session(library.handle, block, second)
    print("verified bitwise scores and cache for", len(lengths), "prefill lengths", flush=True)


def verify_client(library, arguments, examples, references):
    import numpy as np
    from types import SimpleNamespace

    records = []

    def run(**updates):
        result = client_request(library, SimpleNamespace(**(vars(arguments) | updates)), records.append)
        if result.get("status") == "done":
            assert not members(library, thread_path(result["vid"]))
        return result

    prompt = examples["long"]
    source, target = session_prefix("first"), session_prefix("copy")
    original = run(session="first", prompt=prompt, share_prefix=True)
    assert original["cached"] == 0
    np.testing.assert_array_equal(original["tokens"], references["long"]["generated"])
    branch = create_session(library, target, references["long"]["prompt"], True, arguments.nvprof)
    assert read_key(library.handle, target + "position", "int64").item() == 128
    for values, copied in (
        (snapshot(library, source), snapshot(library, target)),
        (
            read_key(library.handle, source + "history", "int64").reshape(1, -1),
            read_key(library.handle, target + "history", "int64").reshape(1, -1),
        ),
    ):
        np.testing.assert_array_equal(values[:, :128], copied[:, :128])
        assert not np.any(copied[:, 128:])
    run(session="first", release_session=True)
    for reuse in (128, 130):
        repeated = run(session="copy", prompt=prompt)
        assert repeated["cached"] == reuse and repeated["tokens"] == original["tokens"]
    drop_session(library.handle, target, branch)
    result = run(session="stream", prompt=examples["beijing"], stream=True, instruction_limit=1900)
    assert result["status"] == "paused" and records
    result = run(resume=result["vid"])
    assert [record["session"] for record in records] == ["stream"] * len(result["tokens"])
    assert [record["index"] for record in records] == list(range(len(result["tokens"])))
    assert [record["token"] for record in records] == result["tokens"]
    np.testing.assert_array_equal(result["tokens"], references["beijing"]["generated"])
    assert "".join(record["delta"] for record in records) == result["text"]
    run(session="stream", release_session=True)
    assert not members(library, "/sessions/")
    print("verified shared prefix, isolated suffix, release and resumed token stream", flush=True)


def check_draft(arguments, library):
    import numpy as np
    from tokenizers import Tokenizer
    from tutorial.cuda import test

    directory = arguments.model.resolve()
    geometry = library.geometry
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    text = "<|im_start|>user\n用中文简要解释为什么月亮有圆缺。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompt = tokenizer.encode(text, add_special_tokens=False).ids
    sample = Sampling(0.7, top_p=0.92, min_p=0.03, presence_penalty=0.25, frequency_penalty=0.3, seed=3701)
    cases = {
        "moon": (64, Sampling(), ""),
        "probabilities": (16, sample, ""),
        "digits": (16, sample, "春[0-9]{5}秋"),
        "alternate": (16, replace(sample, seed=7), "春[0-9]{5}秋"),
        "unicode": (16, sample, "中🪐�"),
    }
    prefix = "/draft/"
    records = {}

    def check_case(name, limit, sampling, pattern):
        rules = grammar_rules(directory, geometry.stops, pattern, limit)

        def run(cost, replay, trace=None):
            info = {}
            tokens, _, _ = generate(
                library,
                prefix,
                prompt,
                limit,
                sampling=sampling,
                grammar=rules,
                reuse=replay,
                verify_history=replay,
                profiler=trace,
                draft_cost=cost,
                statistics=info,
            )
            print("DFlash2", name, "cost", cost, "history", replay, "tokens", len(tokens), info, flush=True)
            return tokens, info

        trace = arguments.nvprof if name in ("moon", "digits") else None
        if name == "alternate":
            changed, partial = run(1, True)
            assert 0 < partial["accepted"] < partial["proposed"]
        expected, ordinary = run(0, False)
        assert not ordinary["proposed"] and ordinary["iterations"] == len(expected)
        if name == "alternate":
            np.testing.assert_array_equal(changed, expected)
            assert expected.tolist() != records["digits"]["generated"].tolist()
        valid = len(prompt) + len(expected) - 1
        baseline = snapshot(library, prefix)[:, :valid].copy()
        for cost, replay in [(1, False), (5, False), (1, True)]:
            actual, report = run(cost, replay, trace if cost == 1 else None)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(snapshot(library, prefix)[:, :valid], baseline)
            if replay and len(expected) >= geometry.verification_rows:
                assert report["proposed"] == report["accepted"] > 0 and not report["model_proposed"]
            elif not replay:
                assert report["model_proposed"] > 0
        answer = tokenizer.decode(expected.tolist(), skip_special_tokens=True)
        assert not pattern or re.fullmatch(pattern, answer)
        print("verified", name, repr(answer[:60]), flush=True)
        records[name] = dict(
            prompt=prompt, generated=expected, limit=limit, sampling=sampling, penalty=1.0, grammar=rules, pattern=pattern
        )

    with test.holder(library.connection):
        weights = prepare_weights(library, directory, arguments.nvprof)
        sessions = initialize_session(library, prefix)
        for name, parameters in cases.items():
            check_case(name, *parameters)
        drop_session(library.handle, prefix, sessions)
        release_weights(library, weights)
    if arguments.deepx_infer:
        previous_runtime(arguments.deepx_infer.resolve(), directory, dict.fromkeys(cases, text), records, geometry)
    verify_cpu_tokens(directory, geometry, records)


def check_large_model(arguments, library, tokenizer, prompts):
    from tutorial.cuda import test

    directory = arguments.model.resolve()
    geometry = library.geometry
    prompts["arithmetic"] = tokenizer.apply_chat_template(
        [dict(role="user", content="What is 17 + 25? Output a single number.")],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    prompts["throughput"] = ", ".join(str(number) for number in range(1, 44)) + ","
    records = {}
    with test.holder(library.connection):
        weights = prepare_weights(library, directory, arguments.nvprof)
        prefix = "/check/"
        allocation = initialize_session(library, prefix)
        for name, text in prompts.items():
            prompt = tokenizer.encode(text, add_special_tokens=False)
            count = 128 if name == "throughput" else min(12, geometry.context + 1 - len(prompt))
            steps = 190 if name == "paris" else 0
            profiler = arguments.nvprof if name == "rome" else None
            tokens, _, _ = generate(library, prefix, prompt, count, steps=steps, profiler=profiler, reuse=False)
            records[name] = dict(prompt=prompt, generated=tokens, limit=count)
            print(
                "generated", name, len(tokens), repr(tokenizer.decode(tokens, skip_special_tokens=True)[:70]), flush=True
            )
        drop_session(library.handle, prefix, allocation)
        verify_history(library, records, arguments.nvprof)
        release_weights(library, weights)
    if arguments.deepx_infer:
        previous_runtime(arguments.deepx_infer.resolve(), directory, prompts, records, geometry)
    verify_cpu_tokens(directory, geometry, records)


def verify_shared_pages(arguments, library, records):
    from argparse import Namespace

    lanes = library.geometry.lanes
    seeds = [[index + 16] * prefix_page for index in range(lanes)]
    suffixes = [records[name]["prompt"] for name in ("paris", "rome", "berlin", "beijing")]
    shifted = seeds[1:] + seeds[:1]
    common = [seeds[1]] * lanes
    replaced = common.copy()
    replaced[1] = seeds[0]
    batches = [seeds, shifted, common, replaced]

    def play(share):
        groups = iter(enumerate(batches))
        finished = {}

        def deliver(event):
            status = event["status"]
            assert status != "rejected", event
            if status == "done":
                batch, lane = map(int, event["session"].split("_"))
                reused = share and batch > 0 and (batch, lane) != (3, 1)
                assert event["cached"] == (prefix_page if reused else 0), event
                finished[batch, lane] = event["tokens"]

        def receive(wait):
            if not wait:
                return []
            for batch, blocks in groups:
                return [
                    (
                        dict(session=f"{batch}_{lane}", prompt=block + suffixes[lane % len(suffixes)], new_tokens=4),
                        deliver,
                    )
                    for lane, block in enumerate(blocks)
                ]
            return None

        request = Namespace(**(vars(arguments) | dict(share_prefix=share, session="pages", stream=False, chat=False)))
        continuous_requests(library, request, receive, lambda info: None)
        assert len(finished) == lanes * len(batches)
        assert not members(library, "/sessions/")
        return finished

    cached = play(True)
    cold = play(False)
    assert cached == cold
    print("verified prefix page rotation, sharing and replacement across", lanes, "requests", flush=True)


def check_batch(arguments, library):
    import numpy as np
    from tutorial.cuda import test
    from transformers import AutoTokenizer

    directory = arguments.model.resolve()
    geometry = library.geometry
    lanes = geometry.lanes
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    prompts = examples(tokenizer)
    prompts["one"] = " hello"
    names = list(prompts)
    prefix = "/check/"
    records = {}
    for name, text in prompts.items():
        prompt = tokenizer.encode(text, add_special_tokens=False)
        records[name] = dict(prompt=prompt, limit=min(12, geometry.context + 1 - len(prompt)))

    with test.holder(library.connection):
        weights = prepare_weights(library, directory, arguments.nvprof)
        allocation = initialize_session(library, prefix)

        def run_batch(names, limits=None, steps=0, profiler=None, penalty=1.0):
            inputs = [records[name]["prompt"] for name in names]
            limits = limits or [records[name]["limit"] for name in names]
            reads, writes = batch_bindings(library, prefix, inputs, limits, penalty)
            identifier, _ = start(library, "generate", reads, writes, steps=steps, profiler=profiler)
            if steps:
                frame = stack_path(identifier)
                while thread_state(library, identifier) == "paused":
                    stack, row = thread_position(library, identifier)
                    if (
                        stack >= 4
                        and (stack > 4 or row > 2)
                        and (
                            len(names) <= lanes
                            or read_key(library.handle, frame + "schedule/admissions", "int64").item() >= 2
                        )
                    ):
                        break
                    subprocess.run(
                        [test.runner, "resume", library.connection, identifier, "--pauseafterinstructions=128"],
                        capture_output=True,
                        check=True,
                        timeout=60,
                    )
                else:
                    raise AssertionError("forward did not pause with a live activation")
                local = (frame + "schedule/activations/hidden").encode()
                hidden = test.device_resource(library.handle, local, None, geometry.activations["hidden"].encode())[0]
                print("paused", identifier, "stack", stack, "row", row, flush=True)
                subprocess.run([test.runner, "resume", library.connection, identifier], check=True)
                test.verify_released(library.handle, hidden)
            assert thread_state(library, identifier) == "done"
            assert session_allocations(library, prefix) == allocation
            sequences = batch_tokens(library, prefix)
            for tokens, limit in zip(sequences, limits):
                assert 0 < len(tokens) <= limit
                assert len(tokens) == limit or tokens[-1] in geometry.stops
                assert not set(tokens[:-1]).intersection(geometry.stops)
            remaining = [0] * lanes
            work = [0] * lanes
            rounds = admissions = mixed = next_request = 0
            while next_request < len(names) or any(remaining):
                if next_request < len(names) and 0 in remaining:
                    admissions += 1
                    for lane in range(lanes):
                        if remaining[lane] or next_request == len(names):
                            continue
                        remaining[lane] = len(sequences[next_request])
                        work[lane] = len(inputs[next_request]) - 1
                        next_request += 1
                    common = min(steps for steps, left in zip(work, remaining) if left)
                    work = [max(0, steps - common) for steps in work]
                budget = 32 - lanes
                mixed += any(work)
                while budget and any(work):
                    for lane in range(lanes):
                        if budget and work[lane]:
                            work[lane] -= 1
                            budget -= 1
                for lane in range(lanes):
                    if remaining[lane] and not work[lane]:
                        remaining[lane] -= 1
                rounds += 1
            frame = stack_path(identifier)
            for field, expected in (("rounds", rounds), ("admissions", admissions), ("mixed", mixed)):
                observed = read_key(library.handle, frame + field, "int64").item()
                assert observed == expected, (field, observed, expected)
            if len(names) > lanes:
                assert admissions >= 2 and mixed > 0
                print(
                    "verified scheduling",
                    admissions,
                    "admissions",
                    rounds,
                    "decode rounds",
                    mixed,
                    "with prefill",
                    flush=True,
                )
            release_thread(library, identifier)
            return sequences

        def capture():
            return snapshot(library, prefix).reshape(lanes, -1, geometry.context, geometry.keys)

        first = names[:lanes]
        outputs = run_batch(first, steps=128)
        before = capture()
        reverse = run_batch(first[::-1], profiler=arguments.nvprof)
        after = capture()
        for lane, name in enumerate(first):
            np.testing.assert_array_equal(outputs[lane], reverse[-lane - 1])
            valid = len(records[name]["prompt"]) + len(outputs[lane]) - 1
            assert np.array_equal(before[lane, :, :valid], after[-lane - 1, :, :valid])
        del before, after
        print("verified bitwise cache across distinct request positions", flush=True)
        for offset in range(0, len(names), lanes):
            chosen = [names[(offset + lane) % len(names)] for lane in range(lanes)]
            result = outputs if not offset else run_batch(chosen)
            for name, tokens in zip(chosen, result):
                if "generated" in records[name]:
                    np.testing.assert_array_equal(tokens, records[name]["generated"])
                records[name]["generated"] = tokens
        queue = (
            ["one", "paris"] + ["berlin"] * (lanes - 2) + ["long", "rome", "chinese", "chat", "arith", "beijing", "one"]
        )
        limits = [1, 12] + [6] * (lanes - 2) + [4, 1, 3, 6, 3, 4, 2]
        for result in (run_batch(queue, limits, steps=128), run_batch(queue, limits, profiler=arguments.nvprof)):
            for name, limit, tokens in zip(queue, limits, result):
                np.testing.assert_array_equal(tokens, records[name]["generated"][:limit])
        np.testing.assert_array_equal(run_batch(["one"])[0], records["one"]["generated"])
        print("verified", len(queue), "requests refilling", lanes, "lanes including pause and resume", flush=True)
        short = run_batch(first, list(range(1, lanes + 1)))
        for index, tokens in enumerate(short):
            np.testing.assert_array_equal(tokens, outputs[index][: index + 1])
        one = run_batch(["one"] * lanes)
        for tokens in one:
            np.testing.assert_array_equal(tokens, records["one"]["generated"])
        penalized = run_batch(["long"] * lanes, penalty=1.1)
        for tokens in penalized:
            np.testing.assert_array_equal(tokens, penalized[0])
        records["penalty"] = dict(records["long"], generated=penalized[0])

        for tokens, limit, capacity in (
            ([-1], 1, lanes),
            ([geometry.vocabulary], 1, lanes),
            ([123], 1, lanes - 1),
            ([123], 0, lanes),
            ([123] * (geometry.context + 1), 1, lanes),
        ):
            inputs = [[123]] * (lanes - 1) + [tokens]
            reads, writes = batch_bindings(library, prefix, inputs, [1] * (lanes - 1) + [limit], capacity=capacity)
            identifier, _ = start(library, "generate", reads, writes)
            assert np.all(read_key(library.handle, prefix + "counts", "int64") == -1)
            release_thread(library, identifier)
        for got, want in zip(run_batch(first), outputs):
            np.testing.assert_array_equal(got, want)
        print("verified divergent lengths, independent stops and invalid batches", flush=True)
        drop_session(library.handle, prefix, allocation)
        verify_shared_pages(arguments, library, records)
        release_weights(library, weights)

    if arguments.deepx_infer:
        previous_runtime(arguments.deepx_infer.resolve(), directory, prompts, records, geometry)
    verify_cpu_tokens(directory, geometry, records)


def check_lookup(arguments, library):
    import numpy as np
    from tutorial.cuda import test
    from tokenizers import Tokenizer

    geometry = library.geometry
    directory = arguments.model.resolve()
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    prompts = {
        "phrase": "The quick brown fox jumps over the lazy dog. " * 6,
        "list": "1 2 3 4 5 " * 10,
        "recent": "1111111111111",
        "reject": "1111111111111",
        "china": "春12345秋春12345秋春12345秋",
        "sample": "11112111121111211112",
        "fresh": "The capital of France is",
    }
    routing = {
        "recent": ("1{12}", 12),
        "reject": ("111212121211", 12),
        "china": ("(?:春12345秋){3}", 21),
        "sample": ("[12]{22}", 22),
    }
    records = {}
    prefix = "/lookup/"
    with test.holder(library.connection):
        weights = prepare_weights(library, directory, arguments.nvprof)
        allocation = initialize_session(library, prefix)
        for name, source in prompts.items():
            prompt = tokenizer.encode(source, add_special_tokens=False).ids
            pattern, limit = routing.get(name, ("", 32))
            grammar = grammar_rules(directory, geometry.stops, pattern, limit)
            method = Sampling(0.7, top_p=0.92, seed=3701) if name in ("sample", "reject") else Sampling()
            reference, _, _ = generate(library, prefix, prompt, limit, reuse=False, grammar=grammar, sampling=method)
            length = len(prompt) + len(reference) - 1
            baseline = snapshot(library, prefix)[:, :length].copy()
            records[name] = dict(
                prompt=prompt,
                generated=reference,
                limit=limit,
                sampling=method,
                penalty=1.0,
                grammar=grammar,
                pattern=pattern,
            )
            reads, writes = request_keys(
                library,
                prefix,
                prompt,
                limit,
                None,
                1.0,
                False,
                True,
                grammar=grammar,
                sampling=method,
                lookup=64 if name == "fresh" else 3,
            )
            trace = arguments.nvprof if name in ("recent", "reject", "sample") else None
            identifier, _ = start(library, "generate", reads, writes, profiler=trace)
            frame = stack_path(identifier)
            actual = read_key(library.handle, prefix + "output", "int64")[
                : read_key(library.handle, prefix + "count", "int64").item()
            ]
            np.testing.assert_array_equal(actual, reference)
            np.testing.assert_array_equal(snapshot(library, prefix)[:, :length], baseline)
            iterations, proposed, accepted, repeated = [
                read_key(library.handle, frame + key, "int64").item()
                for key in ("iterations", "proposed", "accepted", "repeated")
            ]
            assert repeated == proposed and 0 <= accepted <= proposed
            if name == "recent":
                assert accepted == proposed > 0
            if name == "sample":
                assert proposed > 0
            if name == "reject":
                assert accepted < proposed
            if name == "fresh":
                assert proposed == 0 and iterations == len(actual)
            print(
                "verified lookup",
                name,
                len(actual),
                "iterations",
                iterations,
                "proposed",
                proposed,
                "accepted",
                accepted,
                repr(tokenizer.decode(actual.tolist())),
                flush=True,
            )
            release_thread(library, identifier)
        drop_session(library.handle, prefix, allocation)
        release_weights(library, weights)
    if arguments.deepx_infer:
        previous_runtime(arguments.deepx_infer.resolve(), directory, prompts, records, geometry)
    verify_cpu_tokens(directory, geometry, records)


def check_sampling(arguments, library):
    import numpy as np
    from tutorial.cuda import test
    from transformers import AutoTokenizer

    directory = arguments.model.resolve()
    geometry = library.geometry
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    inputs = examples(tokenizer)
    cases = {
        "greedy": ("paris", 1.0, Sampling()),
        "one": ("paris", 1.0, Sampling(1.0, top_k=1)),
        "seed": ("paris", 1.0, Sampling(0.7, 20, 0.9, seed=3701)),
        "vocabulary": ("paris", 1.0, Sampling(1.0, seed=17)),
        "minimum": ("paris", 1.0, Sampling(0.9, 1500, 0.9, 0.024, 0.35, 0.2, 17)),
        "prompt": ("long", 1.1, Sampling(0.75, 50, 0.92, 0.05, 0.25, 0.5, 73)),
        "frequency": ("beijing", 1.0, Sampling(0.0, presence_penalty=0.3, frequency_penalty=0.5)),
        "negative": ("arith", 1.05, Sampling(1.1, 8, 0.75, 0.02, -0.1, -0.5, 2**64 - 1)),
        "peak": ("rome", 1.0, Sampling(1.0, min_p=1.0, seed=73)),
        "chat": ("chat", 1.0, Sampling(0.5, 25, 0.88, seed=17)),
    }
    patterns = {}
    if arguments.check_grammar:
        for invalid in ("[", "[0-9]{64}"):
            try:
                grammar_rules(directory, geometry.stops, invalid, 10)
            except ValueError:
                pass
            else:
                raise AssertionError(invalid)
        patterns = {
            "choice": "A|B",
            "cities": "(?:北京|上海)[0-9]{4}",
            "digits": "[0-9]{6}",
            "minimum": "春[0-9]{5}秋",
            "unicode": "中🪐�",
            "bounded": "[0-9]{7,13}",
            "letters": "[A-Za-z]{1,4}",
            "boolean": r'\{"ok":(?:true|false)\}',
            "ordinary": "",
        }
        cases = {key: ("beijing", 1.0, Sampling()) for key in patterns}
        cases.update(
            cities=("paris", 1.1, Sampling(0.75, 50, 0.92, 0.05, 0.25, 0.5, 73)),
            digits=("paris", 1.0, Sampling(0.7, 5, 0.9, 0.25, 0.25, -0.5, 7)),
            letters=("paris", 1.0, Sampling(1.0, seed=17)),
        )
    records = {}
    prompts = {}
    for name, (example, penalty, method) in cases.items():
        prompts[name] = inputs[example]
        prompt = tokenizer.encode(prompts[name], add_special_tokens=False)
        pattern = patterns.get(name, "")
        limit = 7 if name == "minimum" and pattern else 12
        grammar = grammar_rules(directory, geometry.stops, pattern, limit)
        records[name] = dict(
            prompt=prompt, limit=limit, sampling=method, penalty=penalty, grammar=grammar, pattern=pattern
        )
    with test.holder(library.connection):
        allocations = prepare_weights(library, directory, arguments.nvprof)
        prefix = "/sampling/"
        cache = initialize_session(library, prefix)
        if geometry.lanes > 1:
            for reverse in (False, True):
                jobs = list(records.values())[:: (-1 if reverse else 1)]
                policies = [(job["sampling"], job["penalty"], job["limit"], job["grammar"]) for job in jobs]
                reads, writes = batch_bindings(
                    library, prefix, [job["prompt"] for job in jobs], [job["limit"] for job in jobs], policies=policies
                )
                identifier, _ = start(
                    library,
                    "generate",
                    reads,
                    writes,
                    steps=350 if reverse else 0,
                    profiler=None if reverse else arguments.nvprof,
                )
                if reverse:
                    assert thread_state(library, identifier) == "paused"
                    subprocess.run([test.runner, "resume", library.connection, identifier], check=True, timeout=120)
                for job, tokens in zip(jobs, batch_tokens(library, prefix), strict=True):
                    if reverse:
                        np.testing.assert_array_equal(job["generated"], tokens)
                    else:
                        job["generated"] = tokens
                release_thread(library, identifier)
        else:
            for name, job in records.items():
                trace = arguments.nvprof if name in ("vocabulary", "prompt", "cities", "minimum") else None
                options = {key: job[key] for key in ("sampling", "penalty", "grammar")}
                prompt, limit = job["prompt"], job["limit"]
                generated, _, _ = generate(library, prefix, prompt, limit, profiler=trace, **options)
                job["generated"] = generated
                if name in ("seed", "cities"):
                    repeated, _, _ = generate(library, prefix, prompt, limit, steps=240, reuse=False, **options)
                    np.testing.assert_array_equal(generated, repeated)
                if name in ("minimum", "bounded", "cities", "seed", "prompt", "vocabulary", "digits"):
                    repeated, _, _ = generate(
                        library, prefix, prompt, limit, verify_history=True, profiler=trace, **options
                    )
                    np.testing.assert_array_equal(generated, repeated)
        for name, job in records.items():
            answer = tokenizer.decode(job["generated"], skip_special_tokens=True)
            assert not job["pattern"] or re.fullmatch(job["pattern"], answer), (job["pattern"], answer)
            print("sampled", name, len(job["generated"]), repr(answer), flush=True)
        if not patterns:
            np.testing.assert_array_equal(records["greedy"]["generated"], records["one"]["generated"])
        drop_session(library.handle, prefix, cache)
        release_weights(library, allocations)
    if arguments.deepx_infer:
        previous_runtime(arguments.deepx_infer.resolve(), directory, prompts, records, geometry)
    verify_cpu_tokens(directory, geometry, records)


def reference_sample(record, scores):
    import numpy as np

    options = record["sampling"]
    penalty = np.float32(record["penalty"])
    prompt = record["prompt"]
    predictions = []
    grammar = record["grammar"]
    state = 0
    for index, (row, draw) in enumerate(zip(scores, sample_draws(options.seed, len(scores)))):
        generated = record["generated"][:index]
        seen = np.unique(np.concatenate((prompt, generated)))
        row[seen] = np.where(row[seen] < 0, row[seen] * penalty, row[seen] / penalty)
        tokens, counts = np.unique(generated, return_counts=True)
        row[tokens] -= np.float32(options.presence_penalty) + np.float32(options.frequency_penalty) * counts.astype(
            np.float32
        )
        if grammar[0]:
            options_at_state = {
                grammar[edge]: grammar[edge + 1]
                for edge in range(state + 1, state + 1 + 3 * grammar[state], 3)
                if grammar[edge + 2] < record["limit"] - index
            }
            keep = list(options_at_state)
            scores_at_state = row[keep]
            row.fill(-np.inf)
            row[keep] = scores_at_state
            state = options_at_state[int(record["generated"][index])]
        if options.temperature == 0:
            predictions.append(np.argmax(row))
            continue
        indices = np.argsort(-row, kind="stable")[: options.top_k]
        values = row[indices]
        temperature = np.float32(options.temperature)
        if options.min_p:
            values = values[values.astype(np.float64) - values[0] >= math.log(options.min_p) * float(temperature)]
        cumulative = np.exp(((values - values[0]) / temperature).astype(np.float64)).cumsum()
        cutoff = cumulative.searchsorted(options.top_p * cumulative[-1])
        predictions.append(indices[cumulative.searchsorted(draw * cumulative[cutoff], side="right")])
    return predictions


def check_context(arguments, library):
    from transformers import AutoTokenizer
    from tutorial.cuda import test

    directory = arguments.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    geometry = library.geometry
    colors = ("Yellow", "Blue", "Red", "Green", "White", "Silver")
    places = ("the forest", "the meadow", "the mountain", "an oak tree", "a pine tree")
    entries = [
        f"Entry {index}: {colors[index % len(colors)]} birds nest in {places[index * 13 % len(places)]}.\n"
        for index in range(geometry.context * 15 // 256)
    ]
    entries.insert(len(entries) * 7 // 32, "Important: Alice's favorite instrument is a violin.\n")
    journal = "Read the following nature journal.\n" + "".join(entries)
    questions = {
        "english": "What is Alice's favorite instrument? Answer in a single word.",
        "chinese": "What is Alice's favorite instrument? Answer in Chinese.",
        "rephrased": "Which instrument does Alice like most? Give only the instrument name.",
    }
    prompts = {}
    records = {}
    prefix = "/initial/"
    previous = []
    with test.holder(library.connection):
        weights = prepare_weights(library, directory, arguments.nvprof)
        allocation = initialize_session(library, prefix)
        with test.execution_channel(library.connection) as submit:
            resident = replace(library, submit=submit)
            for name, question in questions.items():
                conversation = [
                    dict(role="system", content="Respond concisely using the information in the text."),
                    dict(role="user", content=journal + question),
                ]
                text = tokenizer.apply_chat_template(
                    conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                prompt = tokenizer.encode(text, add_special_tokens=False)
                limit = 12
                generated, cached, _ = generate(resident, prefix, prompt, limit)
                common = len(os.path.commonprefix((previous, prompt[:-1])))
                assert cached == common, (cached, common)
                assert len(generated) == limit or generated[-1] in geometry.stops
                prompts[name] = text
                records[name] = dict(prompt=prompt, generated=generated, limit=limit, cached=cached)
                previous = prompt + generated[:-1].tolist()
                print(
                    "answer",
                    name,
                    len(prompt),
                    "cached",
                    cached,
                    repr(tokenizer.decode(generated, skip_special_tokens=True)),
                    flush=True,
                )
        drop_session(library.handle, prefix, allocation)
        release_weights(library, weights)
    if arguments.deepx_infer:
        previous_runtime(arguments.deepx_infer.resolve(), directory, prompts, records, geometry)
    verify_cpu_tokens(directory, geometry, records)


def verify_cpu_tokens(directory, geometry, records):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    network = (
        quantized_network(directory)
        if geometry.quantized
        else AutoModelForCausalLM.from_pretrained(
            directory, torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True
        ).eval()
    )
    if geometry.yarn:
        print(
            "Transformers default rotary scale",
            network.model.rotary_emb.attention_scaling,
            "model scale",
            geometry.rotation[1],
            flush=True,
        )
        network.model.rotary_emb.attention_scaling = geometry.rotation[1]
    from transformers import DynamicCache

    argument = "logits_to_keep" if geometry.quantized else "num_logits_to_keep"
    with torch.inference_mode():
        prefix = DynamicCache()
        for name, record in records.items():
            expected = record["generated"]
            history = torch.tensor([record["prompt"] + expected[:-1].tolist()])
            if "cached" in record:
                begin = record["cached"]
                prefix.crop(begin)
                for section in history[:, begin : len(record["prompt"]) - 1].split(256, dim=1):
                    network(input_ids=section, past_key_values=prefix, use_cache=True, **{argument: 1})
                scores = network(
                    input_ids=history[:, -len(expected) :],
                    past_key_values=prefix,
                    use_cache=True,
                    **{argument: len(expected)},
                ).logits[0]
            else:
                scores = network(input_ids=history, use_cache=False, **{argument: len(expected)}).logits[0]
            if name == "penalty":
                for index, row in enumerate(scores):
                    prior = history[0, : len(record["prompt"]) + index].unique()
                    values = row[prior]
                    row[prior] = torch.where(values < 0, values * 1.1, values / 1.1)
            selected = reference_sample(record, scores.numpy()) if "sampling" in record else scores.argmax(-1).numpy()
            np.testing.assert_array_equal(selected, expected, err_msg=name)
    print(
        "verified",
        sum(len(row["generated"]) for row in records.values()),
        "token positions with CPU Transformers",
        flush=True,
    )


def check_decoder(arguments, library):
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from tutorial.cuda import test
    from transformers import AutoTokenizer

    directory = arguments.model.resolve()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    prompts = examples(tokenizer)
    if library.geometry.quantized and library.geometry.hidden > 1024:
        return check_large_model(arguments, library, tokenizer, prompts)
    references = transformer_references(directory, tokenizer, prompts, library.geometry)
    torch.cuda.empty_cache()
    if arguments.deepx_infer:
        previous_runtime(arguments.deepx_infer.resolve(), directory, prompts, references, library.geometry)
    with test.holder(library.connection):
        weight = prepare_weights(library, directory, arguments.nvprof)
        first = initialize_session(library, "/initial/")
        reference = references["paris"]
        compare_session(library, reference, "paris", "/initial/", steps=190)
        compare_session(
            library,
            reference,
            "paris",
            "/initial/",
            expected_reuse=len(reference["prompt"]) - 1,
            profiler=arguments.nvprof,
        )
        allocation = fork_session(library, "/initial/", "/branch/")
        assert set(first).isdisjoint(allocation)
        with ThreadPoolExecutor(2) as pool:
            jobs = [
                pool.submit(compare_session, library, references[name], name, prefix, 3)
                for name, prefix in (("rome", "/initial/"), ("berlin", "/branch/"))
            ]
            for job in jobs:
                job.result()
        drop_session(library.handle, "/initial/", first)
        compare_session(library, references["berlin"], "after source removed", "/branch/", 4)
        drop_session(library.handle, "/branch/", allocation)
        for name in ("beijing", "chat", "chinese", "arith", "long", "limit"):
            allocation = initialize_session(library, "/prompt/")
            compare_session(library, references[name], name, "/prompt/")
            if name == "long":
                compare_session(library, references["penalty"], "penalty cached", "/prompt/", 130)
                compare_session(library, references["penalty"], "penalty fresh", "/prompt/", reuse=False)
            drop_session(library.handle, "/prompt/", allocation)
        worst = max(
            compare_scores(library, data, "/inspect/" + name + "/")
            for name, data in references.items()
            if "reference" in data
        )
        verify_client(library, arguments, prompts, references)
        verify_limits(library, reference)
        verify_history(library, references, arguments.nvprof)
        verify_chunks(library, arguments.nvprof)
        release_weights(library, weight)
    verify_cpu_tokens(directory, library.geometry, references)
    print(
        "Model verified",
        sum(len(data["generated"]) for data in references.values()),
        "generated tokens; maximum absolute error vs FP64",
        worst,
    )


@dataclass(frozen=True)
class DecoderLibrary:
    connection: str
    handle: int
    geometry: DecoderGeometry
    submit: object = None


def line_requests():
    import os
    import select

    pending = b""

    def read(wait):
        nonlocal pending
        if not select.select([sys.stdin], [], [], None if wait else 0)[0]:
            return []
        data = os.read(sys.stdin.fileno(), 65536)
        if not data and not pending:
            return None
        lines = (pending + data).split(b"\n")
        pending = lines.pop() if data else b""
        return [(line, send_line) for line in lines]

    return read


def send_line(record):
    print(json.dumps(record, ensure_ascii=False), file=sys.__stdout__, flush=True)


def prepare_request(message, arguments, geometry, tokenizer, formatter=None):
    name = message.get("session")
    text = message.get("prompt")
    limit = message.get("new_tokens", arguments.new_tokens)
    options = vars(arguments.sampling)
    if (
        set(message) - {"session", "prompt", "new_tokens", "grammar", "repetition_penalty"} - options.keys()
        or not isinstance(name, str)
        or not isinstance(text, (str, list))
        or type(limit) is not int
    ):
        raise ValueError("expected a session, prompt, optional integer new_tokens and known sampling fields")
    penalty = message.get("repetition_penalty", arguments.repetition_penalty)
    pattern = message.get("grammar", arguments.grammar)
    if type(penalty) not in (float, int) or not 0 < penalty <= 3.4028234663852886e38 or not isinstance(pattern, str):
        raise ValueError("expected a positive repetition penalty and a regular expression")
    sampling = Sampling(**{key: message.get(key, default) for key, default in options.items()})
    sampling.candidates(geometry)
    session_prefix(name)
    if isinstance(text, list):
        if arguments.chat or any(
            type(token) is not int or not 0 <= token < geometry.vocabulary or tokenizer.id_to_token(token) is None
            for token in text
        ):
            raise ValueError("expected a known token sequence without chat formatting")
        prompt = text
    else:
        if arguments.chat:
            text = formatter.apply_chat_template(
                [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        prompt = tokenizer.encode(text, add_special_tokens=False).ids
    if not prompt or not 0 < limit <= geometry.context + 1 - len(prompt):
        raise ValueError("request does not fit the context")
    return name, prompt, sampling, penalty, limit, pattern


def continuous_requests(library, arguments, read_requests, ready):
    import numpy as np
    from tokenizers import Tokenizer
    from tutorial.cuda import test

    geometry = library.geometry
    lanes = geometry.lanes
    if lanes == 1:
        raise ValueError("continuous batching requires 2, 4 or 8 lanes")
    if arguments.verify_history or arguments.prompt_lookup:
        raise ValueError("history or prompt lookup requires one lane")
    if not math.isfinite(arguments.repetition_penalty) or arguments.repetition_penalty <= 0:
        raise ValueError("positive repetition penalty required")
    tokenizer = Tokenizer.from_file(str(arguments.model / "tokenizer.json"))
    formatter = None
    if arguments.chat:
        from transformers import AutoTokenizer

        formatter = AutoTokenizer.from_pretrained(arguments.model, local_files_only=True)
    handle = library.handle
    prefix = session_prefix(arguments.session)
    queue = {}
    active = [None] * lanes
    ended = False

    def receive(message, admission, send):
        def notify(status, **fields):
            send(dict(session=name, status=status, **fields))

        if isinstance(message, bytes):
            message = json.loads(message)
        if not isinstance(message, dict):
            raise ValueError("expected a request object")
        if set(message) == {"cancel"}:
            name = message["cancel"]
            if not isinstance(name, str):
                raise ValueError("expected a session name")
            if name in queue:
                del queue[name]
            else:
                lane = next((i for i, job in enumerate(active) if job and job["session"] == name), None)
                if lane is None:
                    raise ValueError("no pending request for this session")
                active[lane] = None
                admission[lane, 0] = -1
            notify("cancelled")
            return
        name, prompt, sampling, penalty, limit, pattern = prepare_request(
            message, arguments, geometry, tokenizer, formatter
        )
        if name in queue or any(job and job["session"] == name for job in active):
            raise ValueError("session already pending")
        grammar = grammar_rules(arguments.model, geometry.stops, pattern, limit)
        queue[name] = dict(
            session=name,
            prompt=prompt,
            limit=limit,
            policy=(sampling, penalty, limit, grammar),
            events=token_events(tokenizer, name, send, limit, geometry.stops),
            notify=notify,
            emitted=0,
        )
        notify("queued", prompt_tokens=len(prompt))

    def observe(lane, token):
        job = active[lane]
        job["events"](job["emitted"], token)
        job["emitted"] += 1

    with own(library, prefix), test.execution_channel(library.connection) as submit:
        library = replace(library, submit=submit)
        if members(library, prefix):
            raise ValueError("continuous batching needs a fresh session")
        allocation = create_session(library, prefix, [], False)
        try:
            start(library, "open_schedule", [], [prefix + "schedule/"])
            arguments_group = [prefix + name for name in ("cache", "schedule/")]
            schedule = geometry.bindings() + [prefix + name for name in ("sampling/", "budget", "stream", "refill")]
            results = arguments_group + [prefix + name for name in ("owners", "output", "counts", "finished")]
            applied = False
            scalar_input(handle, prefix + "budget", 4)
            scalar_input(handle, prefix + "page", prefix_page if arguments.share_prefix else 0)
            allocate(handle, prefix + "stream", "bool", np.bool_, 1)[0] = arguments.stream
            allocate(handle, prefix + "refill", "bool", np.bool_, 1)[0] = True
            write_input(handle, prefix + "output", np.zeros(geometry.context * lanes, dtype=np.int64))
            counts = np.zeros(lanes, dtype=np.int64)
            ready(dict(session=arguments.session, status="ready", lanes=lanes))
            while not ended or queue or any(active):
                admission = np.zeros((lanes, 3), dtype=np.int64)
                if not ended:
                    incoming = read_requests(not queue and not any(active))
                    ended = incoming is None
                    for message, send in incoming or ():
                        try:
                            receive(message, admission, send)
                        except ValueError as error:
                            send(dict(session=None, status="rejected", reason=str(error)))
                prompts = []
                for lane, job in enumerate(active):
                    if not job and queue:
                        job = active[lane] = queue.pop(next(iter(queue)))
                        admission[lane] = [len(job["prompt"]), job["limit"], lane]
                        counts[lane] = 0
                        prompts.extend(job["prompt"])
                if not any(active):
                    continue
                if np.any(admission):
                    owners = np.asarray([i if job else -1 for i, job in enumerate(active)], dtype=np.int64)
                    admission[owners < 0, 0] = -1
                    write_input(handle, prefix + "owners", owners)
                    write_input(handle, prefix + "counts", counts)
                    write_input(handle, prefix + "prompt", prompts)
                    allocate(handle, prefix + "admission", geometry.requests, np.int64, lanes * 3)[:] = (
                        admission.flatten()
                    )
                    policies = [job["policy"] if job else (Sampling(), 1.0, 0, (0,)) for job in active]
                    batch_sampling(library, prefix, policies)
                    if applied:
                        path = (prefix + "sampling/").encode()
                        check(test.space.kvspaceDeleteTree(handle, path, len(path), None, test.text_strict), path)
                    reads = [prefix + name for name in ("prompt", "admission", "owners", "page", "policies/")]
                    start(library, "feed", reads, [prefix + "schedule/", prefix + "sampling/"])
                    applied = True
                    waiting = read_key(handle, prefix + "schedule/waiting", "int64")
                    for lane, job in enumerate(active):
                        if admission[lane, 0] > 0:
                            job["cached"] = len(job["prompt"]) - 1 - int(waiting[lane])
                            job["notify"]("started", lane=lane, cached=job["cached"])
                start(library, "advance", schedule, results, observe=observe if arguments.stream else None)
                counts = read_key(handle, prefix + "counts", "int64").copy()
                if read_key(handle, prefix + "finished", "int64").item():
                    owners = read_key(handle, prefix + "owners", "int64")
                    sequences = batch_tokens(library, prefix)
                    for lane, job in enumerate(active):
                        if job and owners[lane] < 0:
                            tokens = sequences[lane].tolist()
                            if arguments.stream and job["emitted"] != len(tokens):
                                raise RuntimeError("stream length does not match KVSpace")
                            job["notify"](
                                "done",
                                tokens=tokens,
                                text=tokenizer.decode(tokens, skip_special_tokens=True),
                                cached=job["cached"],
                            )
                            active[lane] = None
        finally:
            drop_session(handle, prefix, allocation)


def completion_request(body, arguments, formatter, identifier, chat):
    if not isinstance(body, dict) or body.pop("model", None) != arguments.model.name:
        raise ValueError("expected the published model")
    stream = body.pop("stream", False)
    usage = body.pop("stream_options", {})
    if (
        type(stream) is not bool
        or not isinstance(usage, dict)
        or (usage and not stream)
        or set(usage) - {"include_usage"}
        or type(usage.get("include_usage", False)) is not bool
    ):
        raise ValueError("expected stream and optional stream_options.include_usage")
    limit = body.pop("max_tokens", arguments.new_tokens)
    if chat:
        messages = body.pop("messages", None)
        if (
            not isinstance(messages, list)
            or not messages
            or any(
                not isinstance(message, dict)
                or message.keys() != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or not isinstance(message["content"], str)
                for message in messages
            )
        ):
            raise ValueError("expected text messages with system, user or assistant roles")
        prompt = formatter.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    else:
        prompt = body.pop("prompt", None)
    if set(body) - vars(arguments.sampling).keys() - {"repetition_penalty", "grammar"}:
        raise ValueError("unsupported completion field")
    if body.get("top_k") == -1:
        body["top_k"] = None
    return dict(session=identifier, prompt=prompt, new_tokens=limit, **body), stream, usage.get("include_usage", False)


def session_requests(library, arguments, read_requests, ready):
    from tokenizers import Tokenizer
    from tutorial.cuda import test

    tokenizer = Tokenizer.from_file(str(arguments.model / "tokenizer.json"))
    with test.execution_channel(library.connection) as submit:

        def dispatch(message, session, disconnected, send):
            try:
                name, prompt, sampling, penalty, limit, pattern = prepare_request(
                    message, arguments, library.geometry, tokenizer
                )
                request = argparse.Namespace(
                    **(
                        vars(arguments)
                        | dict(
                            session=session or name,
                            new_tokens=limit,
                            sampling=sampling,
                            repetition_penalty=penalty,
                            grammar=pattern,
                        )
                    )
                )

                def emit(event):
                    if disconnected.is_set():
                        return
                    if not event["index"]:
                        send(dict(status="queued", prompt_tokens=len(prompt)))
                        send(dict(status="started"))
                    send(event)

                resident = replace(library, submit=lambda identifier: submit(identifier, disconnected))
                result = client_request(resident, request, emit, tokenizer, encoded=prompt, temporary=session is None)
                send(result)
            except SessionBusy as error:
                send(dict(status="rejected", reason=str(error), code=409))
            except ValueError as error:
                send(dict(status="rejected", reason=str(error), code=400))
            except (OSError, RuntimeError) as error:
                if isinstance(error, OSError) and error.errno == errno.ECANCELED and disconnected.is_set():
                    print(name, "cancelled", file=sys.stderr, flush=True)
                    return
                print(error, file=sys.stderr, flush=True)
                send(dict(status="rejected", reason="generation failed", code=500))

        ready(dict(status="ready", lanes=1))
        while incoming := read_requests(True):
            (((message, session, disconnected), send),) = incoming
            if not disconnected.is_set():
                dispatch(message, session, disconnected, send)


def completion_usage(length, record):
    count = len(record["tokens"])
    usage = dict(
        prompt_tokens=length,
        completion_tokens=count,
        total_tokens=length + count,
        prompt_tokens_details=dict(cached_tokens=record["cached"]),
    )
    if "decoding" in record:
        statistics = record["decoding"]
        proposed = statistics["proposed"]
        draft = statistics.get("model_proposed", 0)
        usage["decoding"] = dict(
            iterations=statistics["iterations"],
            proposed_tokens=proposed,
            accepted_tokens=statistics["accepted"],
            session_proposals=proposed - draft - statistics["repeated"],
            prompt_proposals=statistics["repeated"],
            model_proposals=draft,
            model_accepted_tokens=statistics.get("model_accepted", 0),
        )
    return usage


def serve_model(library, arguments):
    import queue
    import signal
    import threading
    import uuid
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from jinja2.exceptions import TemplateError
    from transformers import AutoTokenizer
    from tutorial.cuda import test

    weights = ["/weights/" + name for name in library.geometry.uploads]

    def available():
        if not weights_ready(library):
            return False
        result = subprocess.run([test.runner, "holder", library.connection, "--check", *weights], stderr=subprocess.PIPE)
        return result.returncode == 0

    if not available():
        raise ValueError("load weights first and keep the publishing holder running")
    formatter = AutoTokenizer.from_pretrained(arguments.model, local_files_only=True)
    model = arguments.model.name
    incoming = queue.SimpleQueue()
    admission = threading.RLock()
    single = library.geometry.lanes == 1
    pending = {}
    stopping = False
    arguments.stream = True

    class CompletionHandler(BaseHTTPRequestHandler):
        timeout = 15

        def respond(self, status, content):
            data = json.dumps(content, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                ready = not stopping and available()
                self.respond(200 if ready else 503, dict(status="ok" if ready else "unavailable"))
            elif self.path == "/v1/models":
                self.respond(200, dict(object="list", data=[dict(id=model, object="model", owned_by="local")]))
            else:
                self.respond(404, dict(error=dict(message="unknown resource")))

        def do_POST(self):
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                return self.respond(404, dict(error=dict(message="unknown resource")))
            chat = self.path == "/v1/chat/completions"
            identifier = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
            try:
                length = int(self.headers.get("Content-Length", 0))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 1 << 20:
                    raise ValueError("expected a JSON body up to 1 MiB")
                body = json.loads(self.rfile.read(length))
                session = None
                if isinstance(body, dict) and "session" in body:
                    session = body.pop("session")
                    if not single or not isinstance(session, str):
                        raise ValueError("named sessions require one lane and a valid session name")
                    session_prefix(session)
                request, stream, usage = completion_request(body, arguments, formatter, identifier, chat)
            except (TemplateError, ValueError) as error:
                return self.respond(400, dict(error=dict(message=str(error))))
            replies = queue.SimpleQueue()
            if single:
                disconnected = threading.Event()
                request = request, session, disconnected
            with admission:
                conflict = session is not None and session in pending.values()
                accepted = not conflict and not stopping and len(pending) < 8 * library.geometry.lanes
                if accepted:
                    pending[replies] = session
                    incoming.put((request, replies.put))
            if conflict:
                return self.respond(409, dict(error=dict(message="session already active")))
            if not accepted:
                return self.respond(503, dict(error=dict(message="model is busy or stopping")))
            try:
                self.deliver(identifier, chat, stream, usage, replies)
            except (ConnectionError, TimeoutError):
                if single:
                    disconnected.set()
                else:

                    def cancelled(record):
                        print(identifier, record["status"], file=sys.stderr, flush=True)

                    incoming.put((dict(cancel=identifier), cancelled))
            finally:
                with admission:
                    del pending[replies]

        def deliver(self, identifier, chat, stream, include_usage, replies):
            def receive():
                record = replies.get()
                if record is None:
                    raise ConnectionAbortedError()
                return record

            queued = receive()
            if queued["status"] == "rejected":
                return self.respond(queued.get("code", 400), dict(error=dict(message=queued["reason"])))
            length = queued["prompt_tokens"]
            receive()
            kind = ("chat.completion.chunk" if stream else "chat.completion") if chat else "text_completion"
            envelope = dict(id=identifier, model=model, created=int(time.time()), object=kind)

            def event(choices, **fields):
                payload = json.dumps(dict(**envelope, choices=choices, **fields), ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode())

            def choice(delta, finish=None):
                item = dict(index=0, finish_reason=finish)
                if chat:
                    item["delta" if stream else "message"] = delta
                else:
                    item.update(text=delta.get("content", ""), logprobs=None)
                return item

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if chat:
                    event([choice(dict(role="assistant"))])
            while True:
                record = receive()
                if record.get("status") == "done":
                    break
                if record.get("status") == "rejected":
                    if stream:
                        raise ConnectionAbortedError()
                    return self.respond(record["code"], dict(error=dict(message=record["reason"])))
                if stream and record.get("delta"):
                    event([choice(dict(content=record["delta"]))])
            tokens = record["tokens"]
            reason = "stop" if tokens[-1] in library.geometry.stops else "length"
            usage = completion_usage(length, record)
            if not stream:
                result = choice(dict(role="assistant", content=record["text"]), reason)
                return self.respond(200, dict(**envelope, choices=[result], usage=usage))
            event([choice({}, reason)])
            if include_usage:
                event([], usage=usage)
            self.wfile.write(b"data: [DONE]\n\n")

    def read_requests(wait):
        try:
            request = incoming.get(block=wait)
        except queue.Empty:
            return []
        if request is None:
            return None
        requests = [request]
        while len(requests) < library.geometry.lanes and not incoming.empty():
            request = incoming.get()
            if request is None:
                incoming.put(None)
                break
            requests.append(request)
        return requests

    with ThreadingHTTPServer(("127.0.0.1", arguments.serve), CompletionHandler) as server:
        server.daemon_threads = False
        worker = threading.Thread(target=server.serve_forever, args=(0.05,))

        def ready(info):
            worker.start()
            send_line(dict(**info, port=server.server_port, model=model))

        def stop(signum, frame):
            nonlocal stopping
            with admission:
                stopping = True
                incoming.put(None)

        signals = {name: signal.signal(name, stop) for name in (signal.SIGINT, signal.SIGTERM)}
        try:
            schedule = session_requests if single else continuous_requests
            schedule(library, arguments, read_requests, ready)
        finally:
            if worker.is_alive():
                server.shutdown()
                worker.join()
            with admission:
                stopping = True
                for replies in pending:
                    replies.put(None)
            for name, previous in signals.items():
                signal.signal(name, previous)


def repeated_prompts(library, arguments):
    from contextlib import redirect_stdout
    from tokenizers import Tokenizer
    from tutorial.cuda import test

    tokenizer = Tokenizer.from_file(str(arguments.model / "tokenizer.json"))
    formatter = None
    if arguments.chat:
        from transformers import AutoTokenizer

        formatter = AutoTokenizer.from_pretrained(arguments.model, local_files_only=True)
    with test.execution_channel(library.connection) as submit:
        resident = replace(library, submit=submit)
        for line in sys.stdin:
            if library.geometry.lanes == 1:
                arguments.prompt = line.rstrip("\r\n")
            else:
                arguments.batch = json.loads(line)
            begin = time.perf_counter()
            with redirect_stdout(sys.stderr):
                result = client_request(resident, arguments, send_line, tokenizer, formatter)
            result.pop("vid")
            result["elapsed_ms"] = (time.perf_counter() - begin) * 1000
            print(json.dumps(result, ensure_ascii=False), flush=True)


def model_identity(directory, draft=None):
    import hashlib

    digest = hashlib.sha256()
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    ):
        path = directory / name
        if path.is_file():
            content = path.read_bytes()
            digest.update(name.encode() + struct.pack("<Q", len(content)))
            digest.update(content)
    if draft:
        digest.update((draft.directory / "config.json").read_bytes())
    return digest.digest()


def decoder_experiment(arguments, store):
    from tutorial.cuda import test

    if not arguments.layout_only:
        runtime_engine()
    geometry = (
        samples[str(arguments.model)]
        if arguments.layout_only and str(arguments.model) in samples
        else geometry_for(arguments.model)
    )
    if arguments.draft:
        companion = DFlash2(arguments.draft)
        if arguments.layout_only and str(arguments.model) == "qwen3":
            geometry = next(shape for shape in supported_shapes if shape.supports_draft)
        else:
            companion.validate()
        geometry = replace(geometry, draft=companion)
    handle = test.space.kvspaceConnect(store.encode())
    if not handle:
        raise RuntimeError(store)
    try:
        if arguments.store:
            if read_key(handle, "/source/identity", "uint8").tobytes() != model_identity(arguments.model, geometry.draft):
                raise ValueError("model configuration or tokenizer does not match the publication")
            geometry = geometry.published(handle)
        else:
            geometry = replace(geometry, context=arguments.context or geometry.context, lanes=arguments.lanes or 1)
        library = DecoderLibrary(store, handle, geometry)
        if arguments.store:
            from contextlib import redirect_stdout

            if arguments.serve is not None:
                with redirect_stdout(sys.stderr):
                    return serve_model(library, arguments)
            if arguments.continuous:
                with redirect_stdout(sys.stderr):
                    return continuous_requests(library, arguments, line_requests(), send_line)
            if arguments.prompts:
                return repeated_prompts(library, arguments)
            with redirect_stdout(sys.stderr):
                result = client_request(library, arguments, send_line)
            print(json.dumps(result, ensure_ascii=False))
            return
        place_model(library, arguments.layout_only or arguments.check_weights)
        if arguments.compile_cpu:
            subprocess.run(
                [
                    project / "bin/v9",
                    "compile",
                    store,
                    "/lib/deepx/",
                    "--rwfunc-only",
                    "--statistics",
                ],
                check=True,
            )
        if arguments.layout_only:
            return
        if arguments.check_weights:
            return verify_weights(library, arguments.model)
        if arguments.publish:
            import numpy as np

            pack_weights(library, arguments.model)
            identity = model_identity(arguments.model, geometry.draft)
            allocate(handle, "/source/identity", f"[{len(identity)}]uint8", np.uint8, len(identity))[:] = np.frombuffer(
                identity, dtype=np.uint8
            )
            import shlex

            command = [sys.executable, __file__, "--model", str(arguments.model), "--store", store]
            if arguments.draft:
                command.extend(["--draft", str(arguments.draft)])
            print(shlex.join([str(test.runner), "holder", store]))
            print(shlex.join([*command, "--load-weights"]))
            return
        if geometry.draft:
            return check_draft(arguments, library)
        if arguments.check_context:
            return check_context(arguments, library)
        if arguments.check_lookup:
            return check_lookup(arguments, library)
        if arguments.check_grammar or arguments.check_sampling:
            return check_sampling(arguments, library)
        if geometry.lanes > 1:
            return check_batch(arguments, library)
        check_decoder(arguments, library)
    finally:
        test.space.kvspaceClose(handle)


def members(library, directory):
    from tutorial.cuda import test

    path = directory.encode()
    size = test.length()
    listing = test.space.kvspaceList
    listing.argtypes = (*test.path_arguments, test.pointer, test.length, test.pointer, test.pointer, test.pointer)

    def names(buffer, capacity):
        return listing(
            library.handle, path, len(path), None, test.text_strict, buffer, capacity, ctypes.byref(size), None, None
        )

    buffer = ctypes.create_string_buffer(256)
    status = names(buffer, len(buffer))
    while status == -errno.ENOBUFS:
        buffer = ctypes.create_string_buffer(size.value)
        status = names(buffer, len(buffer))
    if status == -errno.ENOENT:
        return []
    check(status, directory)
    return buffer.raw[: size.value].decode().split("\0")[:-1]


def session_prefix(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("session identifiers use letters, digits, _ and -")
    return f"/sessions/{name}/"


def session_of_thread(library, identifier):
    from tutorial.cuda import test

    argument = stack_path(identifier) + "@[2]int32:0,1"
    try:
        path = read_key(library.handle, argument, "uint8").tobytes()
    except FileNotFoundError as error:
        raise ValueError(f"cannot start thread {identifier}: not present in KVSpace") from error
    result = ctypes.create_string_buffer(256)
    size = test.length()
    decode = test.space.kvspaceKeyToText
    decode.argtypes = (
        test.pointer,
        test.length,
        test.pointer,
        ctypes.c_int,
        ctypes.c_int,
        test.pointer,
        test.length,
        test.pointer,
    )
    binary = 1
    check(decode(path, len(path), None, binary, test.text_strict, result, len(result), ctypes.byref(size)), argument)
    cache = result.raw[: size.value].decode()
    match = re.fullmatch(r"/sessions/([^/]+)/cache", cache)
    if not match:
        raise ValueError(f"thread {identifier} is not a generation request")
    return session_prefix(match[1])


class SessionBusy(RuntimeError):
    pass


@contextmanager
def own(library, *keys, available_only=False):
    import socket

    identity = os.stat(library.connection.removeprefix("shm://"))
    namespace = b"\0kvlang." + struct.pack("=IQQ", os.geteuid(), identity.st_dev, identity.st_ino)
    with ExitStack() as locks:
        for key in sorted(set(keys)):
            claim = locks.enter_context(socket.socket(socket.AF_UNIX))
            try:
                claim.bind(namespace + key.encode())
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                if available_only:
                    yield False
                    return
                raise SessionBusy(f"{key} already in use") from error
        yield True


@contextmanager
def construct(library, prefix):
    try:
        yield
    except BaseException:
        if members(library, prefix):
            drop_session(library.handle, prefix)
        raise


def weights_ready(library):
    expected = set(library.geometry.parameters) | {"ready"}
    if library.geometry.draft:
        expected.add("draft/")
    return set(members(library, "/weights/")) == expected


def create_session(library, prefix, prompt, share, profiler=None, parent=None):
    import numpy as np

    if members(library, prefix):
        raise ValueError("destination session exists")
    with construct(library, prefix):
        allocate(library.handle, prefix + "share", "bool", np.bool_, 1)[0] = False
        if not weights_ready(library):
            raise ValueError("load weights first")
        if parent:
            if not members(library, parent):
                raise ValueError("source session does not exist")
            return fork_session(library, parent, prefix)
        if share and len(prompt) > prefix_page:
            with shared_prefix(library, prefix, prompt) as match:
                if match:
                    return fork_session(library, match[0], prefix, match[1], profiler)
        return initialize_session(library, prefix)


@contextmanager
def shared_prefix(library, destination, prompt):
    import numpy as np

    tokens = np.asarray(prompt[:-1], dtype=np.int64)
    limit = tokens.size // prefix_page * prefix_page
    best = 0
    with ExitStack() as selected:
        for name in sorted(members(library, "/sessions/")):
            source = "/sessions/" + name
            if source == destination:
                continue
            with ExitStack() as candidate:
                if not candidate.enter_context(own(library, source, available_only=True)):
                    continue
                keys = members(library, source)
                if (
                    "share" not in keys
                    or "paused" in keys
                    or not read_key(library.handle, source + "share", "bool").item()
                ):
                    continue
                valid = min(limit, read_key(library.handle, source + "position", "int64").item())
                if valid < best + prefix_page:
                    continue
                previous = read_key(library.handle, source + "history", "int64")
                mismatch = np.flatnonzero(previous[:valid] != tokens[:valid])
                count = (int(mismatch[0]) if mismatch.size else valid) // prefix_page * prefix_page
                if count > best:
                    selected.close()
                    selected.enter_context(candidate.pop_all())
                    parent, best = source, count
                    if best == limit:
                        break
        yield (parent, best) if best else None


def weight_action(library, load):
    with own(library, "/weights/"):
        fields = members(library, "/weights/")
        if load:
            if fields:
                raise ValueError("the weight keys are already in use")
            with construct(library, "/weights/"):
                upload_weights(library)
        else:
            if not fields:
                raise ValueError("no weights loaded")
            if "ready" in fields:
                free_key(library.handle, "/weights/ready")
            if members(library, "/sessions/"):
                if "ready" in fields:
                    scalar_input(library.handle, "/weights/ready", len(library.geometry.uploads))
                raise ValueError("release sessions before unloading weights")
            drop_session(library.handle, "/weights/")
        return dict(weights=len(library.geometry.uploads) if load else 0)


def thread_path(identifier):
    return f"/vthread/@uint64:{identifier}/"


def stack_path(identifier, stack=1):
    return f"{thread_path(identifier)}@uint32:{stack}/"


def thread_position(library, identifier):
    return read_key(library.handle, thread_path(identifier) + "‥pc", "uint32")


def thread_state(library, identifier):
    return read_key(library.handle, thread_path(identifier) + "‥status", "uint8").tobytes().decode()


def paused_thread(library, prefix):
    try:
        identifier = read_key(library.handle, prefix + "paused", "uint64").item()
    except FileNotFoundError:
        return None
    if thread_state(library, identifier) == "done":
        free_key(library.handle, prefix + "paused")
        return None
    return identifier


def token_events(tokenizer, session, send, limit, stops, prior=()):
    pending = []
    emitted = 0

    def decode(token, final=False):
        pending.append(token)
        decoded = tokenizer.decode(pending, skip_special_tokens=True)
        if not final and decoded.endswith("\ufffd"):
            return ""
        pending.clear()
        return decoded

    def emit(index, token):
        nonlocal emitted
        if not emitted:
            for previous in prior[:index]:
                decode(int(previous))
                emitted += 1
        if index != emitted:
            raise RuntimeError(f"expected token {emitted}, received {index}")
        delta = decode(token, index + 1 == limit or token in stops)
        send(dict(session=session, index=index, token=token, delta=delta))
        emitted += 1

    return emit


def client_request(library, arguments, send, tokenizer=None, formatter=None, encoded=None, temporary=False):
    from tutorial.cuda import test

    if arguments.load_weights or arguments.unload_weights:
        return weight_action(library, arguments.load_weights)
    lanes = library.geometry.lanes
    if arguments.prompt_lookup > library.geometry.context:
        raise ValueError("suffix length exceeds the context")
    if lanes > 1 and arguments.prompt_lookup:
        raise ValueError("suffix lookup requires a single-request model")
    grammar = grammar_rules(arguments.model, library.geometry.stops, arguments.grammar, arguments.new_tokens)
    if lanes > 1 and (
        arguments.fork_from
        or arguments.stream
        or arguments.share_prefix
        or arguments.no_reuse
        or arguments.verify_history
    ):
        raise ValueError(
            "forking, history verification, prompt streaming and prefix options require a single-request model"
        )
    requested = arguments.resume if arguments.resume is not None else arguments.discard
    prefix = session_of_thread(library, requested) if requested is not None else session_prefix(arguments.session)
    source = session_prefix(arguments.fork_from) if arguments.fork_from else prefix
    session = prefix.split("/")[2]
    with own(library, source, prefix), ExitStack() as cleanup:
        paused = paused_thread(library, source)
        if paused != requested:
            raise SessionBusy(f"{source} cannot start this request, paused thread is {paused}")
        if arguments.discard is not None:
            subprocess.run([test.runner, "discard", library.connection, str(requested)], check=True, timeout=30)
            free_key(library.handle, prefix + "paused")
            if lanes == 1:
                scalar_input(library.handle, prefix + "position", 0)
            return dict(session=session, vid=requested, status="discarded")
        if arguments.release_session:
            if not members(library, prefix):
                raise ValueError("session does not exist")
            drop_session(library.handle, prefix)
            return dict(session=session, status="released")
        if arguments.fork_from:
            create_session(library, prefix, [], False, parent=source)
            return dict(session=session, parent=arguments.fork_from, status="ready")
        if tokenizer is None:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(arguments.model / "tokenizer.json"))
        if arguments.resume is not None:
            identifier = arguments.resume
            command = [test.runner, "resume", library.connection, str(identifier)]
            if arguments.instruction_limit:
                command.append(f"--pauseafterinstructions={arguments.instruction_limit}")
            observe = None
            if lanes == 1 and read_key(library.handle, prefix + "stream", "bool").item():
                previous = read_key(library.handle, prefix + "output", "int64")
                limit = read_key(library.handle, prefix + "limit", "int64").item()
                observe = token_events(tokenizer, session, send, limit, library.geometry.stops, previous)
            result = execute_process(command, observe)
            if result.returncode:
                raise RuntimeError(result.stderr)
        else:
            if encoded is None:
                texts = [arguments.prompt] if lanes == 1 else arguments.batch
                if not isinstance(texts, list) or not texts or not all(isinstance(text, str) for text in texts):
                    raise ValueError("expected text using " + ("--prompt" if lanes == 1 else "--batch"))
                if arguments.chat:
                    if formatter is None:
                        from transformers import AutoTokenizer

                        formatter = AutoTokenizer.from_pretrained(arguments.model, local_files_only=True)
                    texts = [
                        formatter.apply_chat_template(
                            [dict(role="user", content=text)],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                        for text in texts
                    ]
                prompts = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
            else:
                prompts = [encoded]
            limit = arguments.new_tokens
            factor = arguments.repetition_penalty
            if any(
                not prompt or not 0 < limit <= library.geometry.context + 1 - len(prompt) for prompt in prompts
            ) or not (math.isfinite(factor) and factor > 0):
                raise ValueError(
                    f"expected a nonempty prompt, at most {library.geometry.context} input positions and a positive repetition penalty"
                )
            present = members(library, prefix)
            if temporary and present:
                raise SessionBusy("request identity in use")
            if not present:
                create_session(library, prefix, prompts[0], arguments.share_prefix)
            if temporary:
                cleanup.callback(drop_session, library.handle, prefix)
            if lanes == 1:
                import numpy as np

                allocate(library.handle, prefix + "share", "bool", np.bool_, 1)[0] = arguments.share_prefix
                reads, writes = request_keys(
                    library,
                    prefix,
                    prompts[0],
                    limit,
                    None,
                    factor,
                    not arguments.no_reuse,
                    True,
                    arguments.stream,
                    arguments.verify_history,
                    arguments.sampling,
                    grammar,
                    arguments.prompt_lookup,
                    arguments.draft_cost,
                )
            else:
                policies = [(arguments.sampling, factor, limit, grammar)] * len(prompts)
                reads, writes = batch_bindings(library, prefix, prompts, [limit] * len(prompts), policies=policies)
            observe = token_events(tokenizer, session, send, limit, library.geometry.stops) if arguments.stream else None
            identifier = int(start(library, "generate", reads, writes, steps=arguments.instruction_limit, observe=observe)[0])
        state = thread_state(library, identifier)
        record = dict(session=session, vid=identifier, status=state)
        if state == "paused":
            scalar_input(library.handle, prefix + "paused", identifier, "uint64")
            record["stack"], record["row"] = thread_position(library, identifier).tolist()
            return record
        if paused is not None:
            free_key(library.handle, prefix + "paused")
        record.update(batch_timing(library, identifier))
        if lanes == 1 and (
            library.geometry.draft
            or read_key(library.handle, prefix + "verify", "bool").item()
            or read_key(library.handle, prefix + "lookup", "int64").item()
        ):
            record["decoding"] = decoding_statistics(library, identifier)
        release_thread(library, identifier)
        if lanes > 1:
            sequences = batch_tokens(library, prefix)
            return dict(
                record,
                results=[
                    dict(tokens=tokens.tolist(), text=tokenizer.decode(tokens.tolist(), skip_special_tokens=True))
                    for tokens in sequences
                ],
            )
        count = read_key(library.handle, prefix + "count", "int64").item()
        if count < 0:
            raise ValueError("invalid input")
        tokens = read_key(library.handle, prefix + "output", "int64")[:count].tolist()
        return dict(
            record,
            tokens=tokens,
            text=tokenizer.decode(tokens, skip_special_tokens=True),
            cached=read_key(library.handle, prefix + "reused", "int64").item(),
        )


def main(directory):
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Publish and run DeepX through KVLang. With no model, check the TileLang MLP.",
        epilog="""Publish in an unused directory on the CUDA host, then keep holder running.
  python3 rwkernel/tool/%(prog)s --model "$weights" --compile-cpu --publish "$directory"
  ../kvlang/bin/kvlang holder "shm://$directory/space"

In another shell, set weights and directory to the same paths.
  model=(python3 rwkernel/tool/%(prog)s --model "$weights" --store "shm://$directory/space")
  "${model[@]}" --load-weights
  "${model[@]}" --session city --prompt 'The capital of France is' --new-tokens 12
  "${model[@]}" --session city --release-session
  "${model[@]}" --serve 8080
  "${model[@]}" --unload-weights

Stop the service and release all named sessions before unloading and stopping holder.
Use --lanes 4 at publication for continuous batching. Use one lane for named sessions.
The host reads tokenizer and model configuration locally. The execution process uses KVSpace.
""",
    )
    parser.add_argument("--nvprof", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        metavar="DIRECTORY",
        help="model directory for publication or checks. With --store only the matching configuration and tokenizer files are needed",
    )
    parser.add_argument("--deepx-infer", type=Path, metavar="REPOSITORY")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--layout-only", action="store_true")
    mode.add_argument("--check-weights", action="store_true", help="verify the C readers and weight conversion on CPU")
    mode.add_argument(
        "--publish",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="publish source, CUDA binaries and model weights into KVSpace, discarding compiler work files on exit",
    )
    mode.add_argument("--store", metavar="KVSPACE")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--load-weights", action="store_true")
    action.add_argument("--unload-weights", action="store_true")
    action.add_argument("--prompt")
    action.add_argument("--batch", nargs="+", metavar="PROMPT")
    action.add_argument(
        "--serve",
        type=int,
        metavar="PORT",
        help="serve on 127.0.0.1, with named sessions on one lane or continuous batching on 2, 4 or 8 lanes",
    )
    action.add_argument(
        "--continuous",
        action="store_true",
        help="accept live requests and cancellations from newline-delimited JSON on standard input",
    )
    action.add_argument(
        "--prompts",
        action="store_true",
        help="process one prompt per standard input line with a resident execution process",
    )
    action.add_argument("--fork-from", metavar="SOURCE")
    action.add_argument("--resume", type=int, metavar="VID")
    action.add_argument("--discard", type=int, metavar="VID")
    action.add_argument("--release-session", action="store_true")
    parser.add_argument("--session", default="default")
    parser.add_argument(
        "--prompt-lookup",
        metavar="LENGTH",
        type=int,
        default=0,
        help="draft tokens from the latest matching suffix in this request",
    )
    parser.add_argument(
        "--verify-history", action="store_true", help="verify the next 4 or 8 positions using the matching session states"
    )
    parser.add_argument("--draft", type=Path, metavar="WEIGHTS", help="add the DFlash2 companion for Qwen3-8B")
    parser.add_argument(
        "--draft-cost",
        type=int,
        choices=range(9),
        default=1,
        help="minimum average committed tokens per 8-row model proposal, 0 disables and 1 always proposes",
    )
    parser.add_argument(
        "--grammar", default="", metavar="PATTERN", help="constrain the full response to a regular expression"
    )
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument(
        "--check-context",
        action="store_true",
        help="verify long document retrieval, prompt reuse and rewritten questions",
    )
    verification.add_argument(
        "--check-lookup", action="store_true", help="check prompt lookup against ordinary decoding and reference engines"
    )
    verification.add_argument(
        "--check-grammar",
        action="store_true",
        help="compare constrained decoding with CPU references and optional deepx-infer",
    )
    verification.add_argument(
        "--check-sampling", action="store_true", help="compare GPU sampling with CPU references and optional deepx-infer"
    )
    parser.add_argument(
        "--compile-cpu", action="store_true", help="let v9 compile CPU regions of the KVLang driver during publication"
    )
    parser.add_argument("--lanes", type=int, choices=(1, 2, 4, 8))
    parser.add_argument("--context", type=int, choices=context_sizes)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--pauseafterinstructions", dest="instruction_limit", metavar="N", type=int, default=0)
    parser.add_argument("--new-tokens", type=int, default=12)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    for name, default in vars(Sampling()).items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=int if name == "top_k" else type(default), default=default
        )
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--no-reuse", action="store_true")
    reuse.add_argument(
        "--share-prefix", action="store_true", help="publish and reuse whole 128-token prefixes in this store"
    )
    arguments = parser.parse_args()
    serving = arguments.serve is not None
    prompting = arguments.prompt is not None or arguments.prompts
    streaming = prompting or arguments.continuous
    generating = streaming or arguments.batch is not None or serving
    stepwise = arguments.prompt is not None or arguments.batch is not None or arguments.resume is not None
    session_action = (
        arguments.fork_from is not None
        or arguments.resume is not None
        or arguments.discard is not None
        or arguments.release_session
    )
    request = generating or session_action or arguments.load_weights or arguments.unload_weights
    verifying = arguments.check_context or arguments.check_sampling or arguments.check_grammar or arguments.check_lookup
    if bool(arguments.store) != request or (request and not arguments.model):
        parser.error("use --model WEIGHTS --store KVSPACE with one request, session or weight action")
    if serving and not 0 <= arguments.serve <= 65535:
        parser.error("--serve requires a port from 0 to 65535")
    if arguments.draft and (not arguments.model or verifying):
        parser.error("--draft requires a model and its own verification mode")
    if arguments.draft_cost != 1 and not (arguments.draft and (prompting or serving)):
        parser.error("--draft-cost requires a draft model and a prompt")
    arguments.sampling = Sampling(**{name: getattr(arguments, name) for name in vars(Sampling())})
    if (arguments.sampling != Sampling() or arguments.grammar) and not generating:
        parser.error("sampling and grammar require a generation request")
    if arguments.prompt_lookup < 0 or (arguments.prompt_lookup and not (prompting or serving)):
        parser.error("--prompt-lookup requires a nonnegative length and a prompt")
    if arguments.no_reuse and not prompting:
        parser.error("--no-reuse requires --prompt or --prompts")
    if arguments.share_prefix and not (streaming or serving):
        parser.error("--share-prefix requires --prompt, --prompts, --continuous or --serve")
    if arguments.stream and not streaming:
        parser.error("--stream requires --prompt, --prompts or --continuous")
    if arguments.chat and not (streaming or arguments.batch):
        parser.error("--chat requires text input")
    if arguments.verify_history and (arguments.no_reuse or not (prompting or serving)):
        parser.error("--verify-history requires a reusable session with --prompt, --prompts or --serve")
    if arguments.check_weights and (not arguments.model or verifying):
        parser.error("--check-weights requires a model and runs without decoding")
    if verifying and (arguments.store or not arguments.model or arguments.publish or arguments.layout_only):
        parser.error("self checks require model verification")
    if (arguments.check_context or arguments.check_lookup) and (arguments.lanes or 1) != 1:
        parser.error("context and suffix lookup checks require one request")
    if arguments.check_context and arguments.context is None:
        arguments.context = 8192
    if arguments.compile_cpu and (arguments.store or not arguments.model):
        parser.error("--compile-cpu requires a model being published or verified")
    if (arguments.context is not None or arguments.lanes is not None) and (arguments.store or arguments.model is None):
        parser.error("--context and --lanes are fixed when publishing a model")
    if arguments.instruction_limit < 0 or (arguments.instruction_limit and not stepwise):
        parser.error("--pauseafterinstructions requires --prompt, --batch or --resume and a positive count")
    if arguments.deepx_infer and not arguments.model:
        parser.error("--deepx-infer requires --model")
    database = arguments.publish.resolve() if arguments.publish else Path(directory)
    if arguments.publish:
        database.mkdir()
    store = arguments.store or f"shm://{database}/space"
    if arguments.model is not None:
        return decoder_experiment(arguments, store)
    store = store.encode()
    extension = "dylib" if sys.platform == "darwin" else "so"
    interface = ctypes.CDLL(str(project / f"lib/libkvlanglayout.{extension}"))
    plan = layout(store, interface, not (arguments.layout_only or arguments.publish))
    if arguments.layout_only:
        return
    engine = ctypes.CDLL(str(project / f"lib/libruntimec3.{extension}"))
    engine.rwkernel_cuda_target.restype = ctypes.POINTER(Target)
    target = engine.rwkernel_cuda_target()
    if not target:
        raise RuntimeError("runtimec3 cannot select a CUDA architecture")
    target = target.contents
    print(target.architecture.decode(), flush=True)
    library = space_interface(extension)
    interface.kvlangLayoutOpenLibrary.restype = ctypes.c_void_p
    space = ctypes.c_void_p()
    handle = ctypes.c_void_p(interface.kvlangLayoutOpenLibrary(store, ctypes.byref(space)))
    if not handle:
        raise RuntimeError("kvlangLayoutOpenLibrary failed")
    try:
        operators_by_name = publish_operators(store, space, library, target, plan)
        if arguments.publish:
            print(f"kvlang holder {store.decode()}")
            print(f"kvlang run {store.decode()} /lib/tutorial/cuda_forward")
            return
        verify_operators(store, space, operators_by_name, target, arguments.nvprof, plan.dependencies)
    finally:
        interface.kvlangLayoutCloseLibrary(handle)


def verify_operators(store, space, operators_by_name, target, profiler, dependencies):
    engine = runtime_engine()
    from tutorial.cuda.test import execution_channel, holder

    engine.createvthread.argtypes = (
        ctypes.POINTER(Runtime),
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_uint64),
    )
    engine.readvthreadresults.argtypes = (ctypes.POINTER(Runtime), ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint16)
    runtime = Runtime(space)
    try:
        for name in operators_by_name:
            artifact = f"/lib/{mlp_group}/_{name}/{target.path.decode()}"
            check(engine.loadrwkernel(ctypes.byref(runtime), artifact.encode()), artifact)
        with holder(store.decode()):
            verify_handoff(store, profiler)
            with tempfile.TemporaryFile() as diagnostics:
                with execution_channel(store.decode(), diagnostics) as submit:
                    verify(runtime, engine, operators_by_name, dependencies, submit)
                diagnostics.seek(0)
                assert diagnostics.read().count(b"[stale-entry]") == len(operators_by_name) + len(dependencies)
    finally:
        check(engine.unloadrwkernels(ctypes.byref(runtime)), "unloadrwkernels")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        main(directory)
