import argparse
from contextlib import closing, contextmanager
import ctypes
from dataclasses import replace
from itertools import product
import json
from math import isclose
from pathlib import Path
import sqlite3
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
    command = [tools / "kvlang", "run", store, "/lib/" + function]
    command.extend("--read=/test/" + key for key in reads)
    command.extend("--write=/test/" + key for key in writes)
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{function}\n{result.stderr}")
    return [[float(value) for value in line.split()] for line in result.stdout.splitlines()]


def prepare(store):
    command = tools / "kvlanglayout"
    kernels = ("_copy", "_println", "compactarray/_at", "compactarray/_set", "compactarray/_fill",
               "compactarray/_copy", "compactarray/_numel", "compactarray/_reinterpret", "compactarray/_reshape",
               "networld/fs/_read", "string/_encode", "string/_cmp")
    subprocess.run([command, "rwkernel", store, "clang", *(kvlang / "rwkernel" / (name + ".c") for name in kernels),
                    project / "lib/safetensors/_tensor.c"], check=True)
    sources = ("lib/linear", "lib/model/mlp/loader", "lib/model/mlp/forward", "lib/train/loss", "lib/train/optimizer",
               "lib/model/mlp/backward", "tutorial/mlp", "tutorial/01-forward", "tutorial/02-backward", "tutorial/03-train")
    for source in sources:
        subprocess.run([command, project / (source + ".kv"), store], check=True, stdout=subprocess.DEVNULL)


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
    run(store, model + "/forward_cpu", ("loaded/", "sample/input"), ("prediction", "activation"))
    assert struct.unpack("<d", data.get("prediction")) == (10.5,)
    for settings in (dict(shape=(2, 4)), dict(element="I64")):
        try:
            load_sample(store, data, **settings)
        except RuntimeError as error:
            assert model + "/read_tensor" in str(error), error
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
        for weight in weights:
            weight.requires_grad_()
        hidden = torch.relu(linear(features, *weights[:2]))
        prediction = linear(hidden, *weights[2:])[0]
        loss = 0.5 * (prediction - target).square()
        slopes = torch.autograd.grad(loss, weights)
        expected = torch.cat([slope.flatten() for slope in slopes])
        updated = torch.cat([(weight.detach() - rate * slope).flatten() for weight, slope in zip(weights, slopes)])
        value, error, gradient, actual = step()
        for observed, reference in ((value, prediction), (error, loss), (gradient, expected), (actual, updated)):
            result = torch.tensor(observed, dtype=torch.float64)
            torch.testing.assert_close(result, reference.detach(), atol=1e-12, rtol=1e-12)
        maximum = max(maximum, (torch.tensor(gradient, dtype=torch.float64) - expected).abs().max().item())
    print(f"PASS PyTorch CPU, 1105 gradients and updates, max gradient error {maximum:.3g}", flush=True)


def check_gradients(store, data, pytorch):
    def values(key):
        return [value for value, in struct.iter_unpack("<d", data.get(key))]

    def parameters(group):
        return [value for field in fields for value in values(group + field)]

    def step():
        inputs = ("sample/weights/", "sample/input")
        run(store, model + "/forward_cpu", inputs, ("prediction", "activation"))
        data.put("value", data.get("prediction"), "float64")
        run(store, "deepx/train/half_squared_error", ("value", "sample/target"), ("loss", "derivative"))
        run(store, model + "/backward", (*inputs, "activation", "derivative"), ("gradient/",))
        run(store, model + "/train", ("sample/input", "sample/target", "rate"), ("sample/weights/", "step_loss"))
        assert values("step_loss") == values("loss")
        return values("prediction")[0], values("loss")[0], parameters("gradient/"), parameters("sample/weights/")

    def loss(weights):
        hidden = [max(0, weights[2 * row] * left + weights[2 * row + 1] * right + weights[8 + row])
                  for row in range(4)]
        prediction = sum(value * weight for value, weight in zip(hidden, weights[12:16])) + weights[16]
        return 0.5 * (prediction - target) ** 2

    rate = 0.005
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
                identifier = test.execute(store, "/lib/" + model + "/train", steps=16, bindings=bindings)
                while weights() == previous:
                    test.execute(store, identifier, steps=16)
                assert weights()[-1] == previous[-1]
                assert test.execute(store, identifier) == []
            else:
                run(store, model + "/train", inputs, outputs)
            loss, = struct.unpack("<d", data.get("step_loss"))
            check_close(loss, expected[step])
            history.append((loss, weights()))
        return history

    assert train(False) == train(True)
    print("PASS interrupted after a partial parameter update, eight identical losses and weight snapshots", flush=True)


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
        check_gradients(store, data, pytorch)
        data.put("rate", struct.pack("<d", 0.005), "float64")
        check_resume(store, data, losses)
    print(f"PASS 01–03, 272 numerical gradients, ReLU at zero, 289 updates, loss {losses[0]} -> {losses[-1]}", flush=True)
    return losses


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
    ):
        trace = directory / entry
        command = [profiler, "--export-profile", trace, tools / "kvlang", "run", store, "/lib/" + entry,
                   *bindings, "--write=/test/" + entry]
        with tempfile.TemporaryFile(mode="w+") as report:
            with test.holder(store, report):
                subprocess.run(command, check=True, timeout=60)
            report.seek(0)
            statistics = dict(item.split("=") for item in report.read().split()[2:])
        assert struct.unpack("<d", data.get(entry)) == (10.5,)
        transfers, activities = inference.device_activities(trace)
        assert sorted(transfers) == sorted([(1, 16), (1, 64), (1, 32), (1, 32), (1, 8), (2, 8)]), transfers
        assert activities == dict.fromkeys(operations, 1), activities
        assert int(statistics["allocations"]) == int(statistics["released"]) == 5 + len(operations), statistics
        assert int(statistics["peak_tensor_bytes"]) == 160 + 32 * (len(operations) - 1), statistics
        assert int(statistics["peak_capacity_bytes"]) >= int(statistics["peak_tensor_bytes"]), statistics
        with closing(sqlite3.connect(trace)) as profile:
            duration = profile.execute("SELECT sum(end-start) FROM CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL").fetchone()[0]
        print(f"PASS {entry}, {activities}, 152 bytes uploaded, 8 bytes downloaded, {duration} ns, {statistics}")


def check_cuda(profiler):
    with tempfile.TemporaryDirectory() as directory:
        store = f"shm://{directory}/library"
        target = test.cuda_target()
        interface = ctypes.CDLL(str(kvlang / f"lib/libkvlanglayout.{test.extension}"))
        inference.layout(store.encode(), interface, True)
        with connection(store) as handle:
            kernels = inference.publish_operators(store.encode(), handle, test.space, target)
            inference.verify_operators(store.encode(), handle, kernels, target, profiler)
            test.check(test.space.kvspaceMakeIndex(handle, b"/test/", 6, None, test.text_strict), "/test/")
            data = inference.Definition(handle, test.space, "/test/")
            load_sample(store, data)
            command = [tools / "kvlang", "run", store, "/lib/tutorial/cuda_predict", "--read=/test/loaded/",
                       "--read=/test/sample/input", "--write=/test/prediction"]
            with test.holder(store):
                subprocess.run(command, check=True, timeout=60)
            assert struct.unpack("<d", data.get("prediction")) == (10.5,)
            if profiler:
                measure_forward(store, data, profiler, Path(directory))
            print("PASS Safetensors to CUDA, prediction 10.5", flush=True)


def check_inference_layout(geometry):
    with tempfile.TemporaryDirectory() as directory:
        store = f"shm://{directory}/library"
        with connection(store) as handle:
            library = inference.DecoderLibrary(store, handle, geometry)
            try:
                inference.place_model(library, layout_only=True, report=subprocess.PIPE)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(geometry, error.stderr) from error
            source = test.Definition(handle, geometry.inference + "/generate").read(b".src").decode()
    assert f"context_capacity:int64 = {geometry.context}" in source
    assert f"vocabulary_size:int64 = {geometry.vocabulary}" in source
    assert geometry.cache in source
    if geometry.lanes > 1:
        assert f"lane_count:int64 = {geometry.lanes}" in source
    else:
        assert f"verification_rows:int64 = {8 if geometry.draft else 4}" in source


def check_inference_layouts():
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
    options = parser.parse_args()
    if options.cuda or options.nvprof:
        check_cuda(options.nvprof)
    with tempfile.TemporaryDirectory() as directory:
        store = f"shm://{directory}/library"
        prepare(store)
        expected = check_lessons(store, options.pytorch)
        if options.v9:
            command = [tools / "v9", "compile", store, "/lib/deepx/", "--rwfunc-only"]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            for name in ("_relu", "train/_half_squared_error", "train/_gradient_descent"):
                assert f"/lib/deepx/{name}/cpu/" in result.stdout, result.stderr
            assert f"/lib/{model}/update/.region/" in result.stdout, result.stderr
            assert check_lessons(store, options.pytorch) == expected
    if options.layouts:
        check_inference_layouts()


if __name__ == "__main__":
    main()
