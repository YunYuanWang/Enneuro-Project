"""Rebuild doc/index.html, or validate the checked-in manual with --check --smoke."""

import argparse
import ast
import contextlib
import inspect
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from enum import Enum
from functools import cached_property
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "doc" / "index.html"
SCRIPT = HERE / "train_example.py"
sys.path.insert(0, str(ROOT / "code"))
os.environ.setdefault("MPLBACKEND", "Agg")

import eneuro
from eneuro.base import Tensor
from eneuro.utils.cuda_ops import OPS
from reference import (
    agent, core, cuda, distributed, extended, graph, http_api,
    operators, profiling, serving, training,
)

PACKAGES = (
    "eneuro.base", "eneuro.nn", "eneuro.data", "eneuro.train", "eneuro.agent",
    "eneuro.ao", "eneuro.explainability", "eneuro.profiling", "eneuro.utils",
    "eneuro.distributed", "serving",
)
SOURCES = (core, operators, training, cuda, agent, extended, graph, profiling, distributed, serving, http_api)
QUICK = [
    ("张量与梯度", """from eneuro.base import Tensor

x = Tensor([1., 2., 3.], requires_grad=True)
y = x * x + 2 * x
y.backward()

print(x.grad.data)  # [4. 6. 8.]""", "backward() 从每个输出分量传回单位梯度。对于 y = x² + 2x，得到的梯度为 2x + 2。"),
    ("搭建网络", """import numpy as np
from eneuro import nn
from eneuro.base import Tensor, relu

model = nn.Sequential(nn.Linear(16, in_size=2), relu, nn.Linear(3))
x = Tensor(np.ones((4, 2), dtype=np.float32))
print(model(x).shape)  # (4, 3)""", "批次包含 4 个二维样本。隐藏层将每个样本映射为 16 个特征，输出层为每个样本生成 3 个类别分数。"),
    ("更新参数", """from eneuro import nn
from eneuro.base import Tensor

model = nn.Linear(2, in_size=2)
opt = nn.optim.SGD(model.get_params_list(), lr=0.05)
opt.zero_grad()
scores = model(Tensor([[1., 0.], [0., 1.]]))
loss = nn.loss.crossEntropyError(scores, Tensor([0, 1]))
loss.backward()
opt.step()
print(float(loss.data))""", "交叉熵接收原始类别分数和整数标签。每批先清空旧梯度，再做前向、反向和参数更新。"),
]


def check_coverage(entries, aliases):
    """Check leaf modules too, including data/ and optional APIs, without starting servers."""
    exposed = set(entries) | set(aliases)
    missing = []
    for path in sorted((ROOT / "code" / "eneuro").rglob("*.py")):
        if path.name.startswith("_"):
            continue
        module = ".".join(path.relative_to(ROOT / "code").with_suffix("").parts)
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for definition in tree.body:
            if not isinstance(definition, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if definition.name.startswith("_") or definition.name == "main":
                continue
            key = f"{module}.{definition.name}"
            if key not in exposed:
                missing.append(key)
    if missing:
        raise ValueError(f"Undocumented definitions: {missing}")

    routes = set()
    web = ROOT / "code" / "web_server"
    paths = [web / "main.py", *(web / "routers").glob("*.py"), ROOT / "code/serving/server.py"]
    for path in paths:
        service = "serving" if path.name == "server.py" else "web_server"
        source = path.read_text(encoding="utf-8-sig")
        prefix = re.search(r"""APIRouter\(\s*prefix=["']([^"']+)""", source)
        base = prefix.group(1) if prefix else ""
        for verb, route in re.findall(r"""@(?:router|app|self\.app)\.(get|post|put|patch|delete)\(["']([^"']*)""", source):
            routes.add(f"{service}.{verb.upper()} {base}{route}")
    changes = routes.symmetric_difference(http_api.ENTRIES)
    if changes:
        raise ValueError(f"HTTP reference out of sync: {sorted(changes)}")


def api_objects():
    entries = {}
    for source in SOURCES:
        for name, (usage, example) in source.ENTRIES.items():
            if name in entries or not usage.strip() or not example.strip():
                raise ValueError(f"Duplicate or incomplete API entry: {name}")
            compile(example, name, "exec")
            entries[name] = usage, example

    # A short re-export shares one page and one runnable example with the original.
    aliases = {}
    missing = []
    for path in PACKAGES:
        package = import_module(path)
        for name in package.__all__:
            obj = getattr(package, name)
            key = f"{path}.{name}"
            if inspect.ismodule(obj):
                if not any(k.startswith(key + ".") for k in entries):
                    missing.append(key)
            elif key not in entries:
                source = f"{getattr(obj, '__module__', '')}.{name}"
                if source in entries:
                    aliases[key] = source
                else:
                    missing.append(key)
            elif inspect.isclass(obj):
                for member, value in vars(obj).items():
                    descriptor = isinstance(value, (property, cached_property, classmethod, staticmethod))
                    if member.startswith("_") or not (descriptor or inspect.isfunction(value)):
                        continue
                    full_name = f"{key}.{member}"
                    if full_name not in entries:
                        if member == "forward" and path == "eneuro.nn":
                            usage, example = entries[key]
                            entries[full_name] = ("通过层实例调用 forward。" + usage, example)
                        else:
                            missing.append(full_name)
    for module in ("eneuro.base.functions", "eneuro.nn.init", "eneuro.nn.optim",
                   "eneuro.nn.loss", "eneuro.nn.module", "eneuro.data.transform",
                   "eneuro.base.cuda.dispatch"):
        for name, obj in vars(import_module(module)).items():
            if name.startswith("_") or getattr(obj, "__module__", "") != module:
                continue
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            full_name = module + "." + name
            short = module.rsplit(".", 1)[0] + "." + name
            if full_name not in entries:
                if short in entries:
                    aliases[full_name] = short
                else:
                    missing.append(full_name)
    if missing:
        raise ValueError(f"Undocumented public API: {missing}")
    # Include the definition paths in search, even if users normally import a re-export.
    for key in entries:
        if key in http_api.ENTRIES:
            continue
        parent, obj = resolve(key)
        if inspect.isclass(parent) or not (inspect.isclass(obj) or inspect.isfunction(obj)):
            continue
        original = f"{obj.__module__}.{obj.__qualname__}"
        if original not in entries and "<locals>" not in original and original.startswith(("eneuro.", "serving.")):
            aliases.setdefault(original, key)
    for name in ("to", "params", "cleargrads", "initialize_weights", "get_params_list",
                 "named_parameters", "register_forward_hook", "register_backward_hook", "forward"):
        aliases[f"eneuro.nn.module.Layer.{name}"] = f"eneuro.nn.Module.{name}"
    check_coverage(entries, aliases)
    return entries, aliases


def resolve(name):
    parts = name.split(".")
    obj = import_module(parts[0])
    parent = None
    for index, part in enumerate(parts[1:], 2):
        parent = obj
        if inspect.ismodule(obj) and not hasattr(obj, part):
            obj = import_module(".".join(parts[:index]))
        elif obj is Tensor and part in {"device", "grad", "requires_grad", "creator"}:
            obj = getattr(Tensor([1.]), part)
        else:
            obj = getattr(obj, part)
    return parent, obj


def format_value(value):
    if isinstance(value, Path):
        from eneuro.distributed.autodrive import DEFAULT_DATA_DIR
        from eneuro.distributed.mnist import DEFAULT_MNIST_PATH

        if value == DEFAULT_DATA_DIR:
            return "DEFAULT_DATA_DIR"
        if value == DEFAULT_MNIST_PATH:
            return "DEFAULT_MNIST_PATH"
    if value is OPS:
        return "OPS"
    if inspect.isfunction(value):
        return value.__name__
    return repr(value)


def describe(name):
    if name in http_api.ENTRIES:
        return {"kind": "HTTP", "signature": name.split(".", 1)[1]}
    parent, obj = resolve(name)
    if inspect.isclass(obj) and issubclass(obj, Enum):
        return {"kind": "枚举", "signature": name + " · " + " | ".join(obj.__members__)}
    if isinstance(obj, (property, cached_property)) or not callable(obj):
        kind = "属性" if inspect.isclass(parent) else "常量"
        return {"kind": kind, "signature": name}
    kind = "类" if inspect.isclass(obj) else "方法" if inspect.isclass(parent) else "函数"
    signature = inspect.signature(obj)
    params = list(signature.parameters.values())
    if params and kind == "方法" and (params[0].name in {"self", "cls"} or
                                     name in {"eneuro.base.Tensor.dot", "eneuro.base.Tensor.matmul"}):
        params.pop(0)
    displayed, names, has_star = [], [], False
    for param in params:
        value = param.name
        if param.kind == param.VAR_POSITIONAL:
            value = "*" + value
            has_star = True
        elif param.kind == param.VAR_KEYWORD:
            value = "**" + value
        elif param.kind == param.KEYWORD_ONLY and not has_star:
            displayed.append("*")
            has_star = True
        names.append(param.name)
        if param.annotation is not param.empty:
            hint = param.annotation
            value += ": " + (hint if isinstance(hint, str) else inspect.formatannotation(hint))
        if param.default is not param.empty:
            value += (" = " if param.annotation is not param.empty else "=") + format_value(param.default)
        displayed.append(value)
    text = name + "(" + ", ".join(displayed) + ")"
    if re.search(r" at 0x[0-9A-Fa-f]+", text):
        raise ValueError(f"Unstable default argument: {text}")
    if kind != "类" and signature.return_annotation is not inspect.Signature.empty:
        hint = signature.return_annotation
        text += " → " + (hint if isinstance(hint, str) else inspect.formatannotation(hint))
    return {"kind": kind, "signature": text, "params": names}


def build():
    entries, aliases = api_objects()
    api = {}
    for name, (usage, example) in entries.items():
        api[name] = {**describe(name), "usage": usage, "code": example}
    script = SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(script)
    sections = {node.name: ast.get_source_segment(script, node)
                for node in tree.body if isinstance(node, ast.FunctionDef)}
    for _, example, _ in QUICK:
        compile(example, "quickstart", "exec")
    data = dict(version=eneuro.__version__, api=api, aliases=aliases, quick=QUICK,
                script=script, sections=sections, start=http_api.START)
    template = (HERE / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, indent=1).replace("<", r"\u003c")
    page = template.replace("/* STYLES */", (HERE / "style.css").read_text(encoding="utf-8"))
    page = page.replace("/* APPLICATION */", (HERE / "app.js").read_text(encoding="utf-8"))
    page = page.replace("<!-- CONTENT -->", payload)
    print(f"{len(api)} API entries ({len(http_api.ENTRIES)} HTTP), {len(aliases)} aliases")
    return page


def smoke():
    import numpy as np

    examples = {name: code for name, code, _ in QUICK}
    for source in (core, training, operators, graph):
        examples.update({name: code for name, (_, code) in source.ENTRIES.items()
                         if name != "eneuro.global_config.visualize_model_first_batch"})
    for name, code in examples.items():
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code, name, "exec"), {})
        except Exception as error:
            raise RuntimeError(f"Example failed: {name}") from error
    print(f"{len(examples)} CPU examples passed")
    with tempfile.TemporaryDirectory() as directory:
        for mode in ("direct", "agent"):
            result = subprocess.run([sys.executable, str(SCRIPT), "--mode", mode, "--output", directory],
                                    text=True, stdout=subprocess.PIPE, check=True)
            print(result.stdout.strip())
            with np.load(Path(directory) / f"{mode}.npz", allow_pickle=False) as weights:
                if not weights.files or not all(np.isfinite(w).all() for w in weights.values()):
                    raise RuntimeError(f"Invalid checkpoint for {mode}")
            if "test_acc=" not in result.stdout or "nan" in result.stdout.lower().split("weights=")[0]:
                raise RuntimeError(f"Missing or invalid evaluation for {mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the published HTML is stale")
    parser.add_argument("--smoke", action="store_true", help="Run CPU examples and both training paths")
    args = parser.parse_args()
    page = build()
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != page:
            parser.error("doc/index.html is stale. Rebuild with python doc/html/build.py")
        print("doc/index.html is current")
    else:
        OUTPUT.write_text(page, encoding="utf-8", newline="\n")
    if args.smoke:
        smoke()


if __name__ == "__main__":
    main()
