import argparse
from contextlib import contextmanager
from itertools import product
from math import isclose
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

tutorial = Path(__file__).resolve().parent
project = tutorial.parent
sys.path.insert(0, str(project / "rwkernel/tool"))
from tilelang_forward import Definition, project as kvlang
from tutorial.cuda import test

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
               "compactarray/_copy", "compactarray/_numel")
    subprocess.run([command, "rwkernel", store, "clang", *(kvlang / "rwkernel" / (name + ".c") for name in kernels)], check=True)
    sources = ("lib/linear", "lib/model/mlp/loader", "lib/model/mlp/forward", "lib/train/loss", "lib/train/optimizer",
               "lib/model/mlp/backward", "tutorial/mlp", "tutorial/01-forward", "tutorial/02-backward", "tutorial/03-train")
    for source in sources:
        subprocess.run([command, project / (source + ".kv"), store], check=True, stdout=subprocess.DEVNULL)


@contextmanager
def fixture(store):
    handle = test.space.kvspaceConnect(store.encode())
    if not handle:
        raise RuntimeError(store)
    try:
        test.check(test.space.kvspaceMakeIndex(handle, b"/test/", 6, None, test.text_strict), "/test/")
        yield Definition(handle, test.space, "/test/")
    finally:
        test.space.kvspaceClose(handle)


def check_close(actual, expected):
    assert isclose(actual, expected, abs_tol=2e-8, rel_tol=2e-8), (actual, expected)


def check_gradients(store, data):
    def values(key):
        return [value for value, in struct.iter_unpack("<d", data.get(key))]

    def parameters(group):
        return [value for field in fields for value in values(group + field)]

    def loss(weights):
        hidden = [max(0, weights[2 * row] * left + weights[2 * row + 1] * right + weights[8 + row])
                  for row in range(4)]
        prediction = sum(value * weight for value, weight in zip(hidden, weights[12:16])) + weights[16]
        return 0.5 * (prediction - target) ** 2

    rate = 0.005
    data.put("rate", struct.pack("<d", rate), "float64")
    inputs = ("sample/weights/", "sample/input")
    for signs in (*product((-1, 1), repeat=4), (0, 0, 0, 0)):
        run(store, "tutorial/sample", writes=("sample/",))
        left, right = values("sample/input")
        target, = values("sample/target")
        matrix = values("sample/weights/hidden_weight")
        bias = [sign * (row + 1) - matrix[2 * row] * left - matrix[2 * row + 1] * right
                for row, sign in enumerate(signs)]
        data.put("sample/weights/hidden_bias", struct.pack("<4d", *bias), "[4]float64")
        original = parameters("sample/weights/")
        run(store, model + "/forward_cpu", inputs, ("prediction", "activation"))
        assert values("activation") == [max(0, sign * (row + 1)) for row, sign in enumerate(signs)]
        data.put("value", data.get("prediction"), "float64")
        run(store, "deepx/train/half_squared_error", ("value", "sample/target"), ("loss", "derivative"))
        check_close(values("loss")[0], loss(original))
        run(store, model + "/backward", (*inputs, "activation", "derivative"), ("gradient/",))
        gradient = parameters("gradient/")
        run(store, model + "/train", ("sample/input", "sample/target", "rate"), ("sample/weights/", "step_loss"))
        check_close(values("step_loss")[0], loss(original))
        updated = parameters("sample/weights/")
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


def check_lessons(store):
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
    with fixture(store) as data:
        check_gradients(store, data)
    print(f"PASS 01–03, 272 numerical gradients, ReLU at zero, 289 updates, loss {losses[0]} -> {losses[-1]}", flush=True)
    return losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v9", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        store = f"shm://{directory}/library"
        prepare(store)
        expected = check_lessons(store)
        if options.v9:
            command = [tools / "v9", "compile", store, "/lib/deepx/", "--rwfunc-only"]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            for name in ("_relu", "train/_half_squared_error", "train/_gradient_descent"):
                assert f"/lib/deepx/{name}/cpu/" in result.stdout, result.stderr
            assert check_lessons(store) == expected
    if options.cuda:
        subprocess.run([sys.executable, "-B", project / "rwkernel/tool/tilelang_forward.py"], check=True)


if __name__ == "__main__":
    main()
