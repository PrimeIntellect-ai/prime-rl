"""prime-rl's GPU test suites, and which of their groups a change can break.

    python scripts/gpu_ci.py --suite full --base <commit>   # the groups to run for the changes since that commit
    python scripts/gpu_ci.py --suite full                   # every group

`scripts/modal_ci.py` runs the groups. A group runs if a changed file is among the files its tests use: the modules they
import, directly or not, the modules of the processes they launch (`uv run rl ...`), and the configs and submodules both
read. The imports come from the source, so there are no path lists to maintain. The nightly run of every group catches
what they miss.
"""

import argparse
import ast
import json
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fnmatch import fnmatch
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE_ROOTS = ("src", "packages/prime-rl-configs/src", "")
# Changes that can break any group: the environment, and how the groups run
COMMON_FILES = (
    "uv.lock",
    "pyproject.toml",
    "packages/*/pyproject.toml",
    "scripts/gpu_ci.py",
    "scripts/modal_ci.py",
    ".github/workflows/gpu*.yml",
)
# Data files no GPU test reads: the CPU tests render the Slurm and Kubernetes templates
IGNORED_FILES = ("src/prime_rl/templates/*", "*.md")
# The packages of the submodules, by submodule
SUBMODULES = {
    "deps/verifiers": "verifiers",
    "deps/renderers": "renderers",
    "deps/pydantic-config": "pydantic_config",
    "deps/prime-kernels": "prime_kernels",
    # verifiers loads the tasksets by name
    "deps/prime-envs": "verifiers",
}
COMPONENTS = "prime_rl.components"
MODELS = "prime_rl.trainer.models"


@dataclass(frozen=True)
class Group:
    name: str
    gpus: int
    paths: tuple[str, ...] = ()
    """Test files or node ids"""
    timeout: int = 20
    """Minutes"""
    gpu: str = "H100"
    """Modal GPU type. Modal may serve an H200 for H100, the same architecture."""
    vram: int = 8
    """GiB the group needs on each of its GPUs. Groups share the GPUs as long as their sum fits."""
    shards: int = 1
    """Processes the group's tests are split across, to run at the same time."""
    models: tuple[str, ...] | None = None
    """The model families the group trains. None: any."""
    containers: int = 0
    """Containers of its own that the shards are spread over, apart from the other groups, whose CPU use would slow
    this one down, and the other way round. 0: run in the container of its GPU type."""


@dataclass(frozen=True)
class Suite:
    marker: str
    groups: tuple[Group, ...]
    ignore: tuple[str, ...] = ()

    def claimed_files(self, gpu: str) -> list[str]:
        """The files that the groups on this GPU type name, which their rest group leaves out."""
        paths = (path.split("::")[0] for group in self.groups if group.gpu == gpu for path in group.paths)
        return list(dict.fromkeys(paths))

    def pytest_args(self, group: Group) -> list[str]:
        if group.paths:
            return [*group.paths, "-m", self.marker]
        ignored = [f"--ignore={path}" for path in (*self.claimed_files(group.gpu), *self.ignore)]
        return ["tests/unit", "tests/integration", "-m", self.marker, *ignored]

    def test_files(self, group: Group) -> set[str]:
        if group.paths:
            return {path.split("::")[0] for path in group.paths}
        claimed = set(self.claimed_files(group.gpu))
        files = {path.relative_to(REPO).as_posix() for path in (REPO / "tests").glob("*/**/test_*.py")}
        return {
            file
            for file in files - claimed - set(self.ignore)
            if file.startswith(("tests/unit/", "tests/integration/"))
            and re.search(rf"mark\.{self.marker}\b", (REPO / file).read_text())
        }


UNIT_MODELS = "tests/unit/train/models"
MODELEXPRESS = "tests/integration/test_modelexpress_bit_exact.py"
MODELEXPRESS_LORA = f"{MODELEXPRESS}::test_modelexpress_merged_lora_update_is_bit_exact"
MODELEXPRESS_FULL = tuple(
    f"{MODELEXPRESS}::test_modelexpress_update_{name}"
    for name in ("is_bit_exact", "keeps_the_vision_weights", "is_bit_exact_from_a_restarted_trainer")
)
MODELEXPRESS_LAYOUTS = tuple(
    f"{MODELEXPRESS}::test_{name}"
    for name in (
        "modelexpress_update_is_bit_exact_across_layouts",
        "modelexpress_merged_lora_update_is_bit_exact_across_layouts",
        "modelexpress_update_is_bit_exact_from_a_restarted_trainer_across_layouts",
        "modelexpress_update_is_bit_exact_on_prefill_and_decode",
        "modelexpress_update_is_bit_exact_with_a_shared_host_table",
        "modelexpress_distributed_quantized_update_is_bit_exact",
        "sparse_update_is_bit_exact_across_layouts",
        "an_engine_that_restarted_catches_up_from_the_log_of_sparse_updates",
    )
)
MULTI_GPU = dict(gpus=8, timeout=120, shards=24, containers=4, paths=MODELEXPRESS_LAYOUTS)
RL = dict(gpus=2, timeout=30, vram=14, models=("qwen3",))
SUITES = {
    "tiny": Suite(
        marker="tiny",
        groups=(
            Group("rl", paths=("tests/integration/test_reverse_text_tiny.py",), **RL),
            Group("sft", paths=("tests/integration/test_reverse_text_sft.py",), **RL),
            Group("invariance", gpus=2, paths=("tests/unit/train/test_distributed_invariance.py",)),
            Group("offload", gpus=2, paths=("tests/unit/train/test_offload_checkpoint.py",)),
            Group("rest", gpus=1),
        ),
    ),
    "full": Suite(
        marker="gpu",
        ignore=(
            # The full suite's RL runs cover it
            "tests/integration/test_reverse_text_tiny.py",
        ),
        groups=(
            # The longest first: a run takes as long as its last job
            Group("compile", gpus=2, timeout=60, shards=4, paths=("tests/unit/train/test_compile.py",)),
            Group("invariance", gpus=2, timeout=60, paths=("tests/unit/train/test_distributed_invariance.py",)),
            # Each integration test starts its own RL or SFT runs
            *(
                Group(test, paths=(f"tests/integration/test_{test}.py",), **RL)
                for test in (
                    "reverse_text",
                    "reverse_text_lora",
                    "reverse_text_sft",
                    "reverse_text_sft_lora",
                    "alphabet_sort",
                    "pretrain",
                )
            ),
            # These also serve a frozen reference model on the inference GPU
            *(
                Group(test, paths=(f"tests/integration/test_{test}.py",), **{**RL, "vram": 20})
                for test in ("reverse_text_rl_opd", "reverse_text_rl_sft")
            ),
            Group(
                "reverse_text_moe",
                paths=("tests/integration/test_reverse_text_moe.py",),
                **{**RL, "models": ("glm4_moe",)},
            ),
            Group("offload", gpus=2, paths=("tests/unit/train/test_offload_checkpoint.py",)),
            Group("vllm-parity", gpus=1, shards=2, timeout=40, paths=(f"{UNIT_MODELS}/test_vllm_parity.py",)),
            Group(
                "dsv4",
                gpus=1,
                timeout=40,
                paths=(f"{UNIT_MODELS}/test_deepseek_v4_kernels.py", f"{UNIT_MODELS}/test_deepseek_v4.py"),
                models=("deepseek_v4",),
            ),
            # From one trainer GPU to one engine GPU. The `modelexpress` suite runs the other layouts.
            # Every case starts five processes that compile, so more cases at once are not faster.
            Group("modelexpress", gpus=2, timeout=75, shards=4, paths=MODELEXPRESS_FULL, containers=1),
            Group("modelexpress-lora", gpus=2, timeout=75, shards=4, paths=(MODELEXPRESS_LORA,), containers=1),
            Group("rest", gpus=2, timeout=40, shards=3),
            # Kernels that only run on Blackwell, or run other code there than on Hopper. B200s cost more, so these groups
            # list what they run and have no rest group.
            Group(
                "b200-vllm-parity",
                gpus=1,
                timeout=30,
                gpu="B200",
                shards=3,
                paths=(f"{UNIT_MODELS}/test_vllm_parity.py",),
            ),
            Group("b200-modelexpress", gpus=2, timeout=75, gpu="B200", shards=4, paths=(MODELEXPRESS,)),
            Group(
                "b200-kernels",
                gpus=1,
                timeout=25,
                gpu="B200",
                paths=(
                    f"{UNIT_MODELS}/test_deepseek_v4_kernels.py",
                    f"{UNIT_MODELS}/test_fp8_indexer.py",
                    f"{UNIT_MODELS}/test_fp8_utils.py",
                    f"{UNIT_MODELS}/test_fp8_grouped_gemm.py",
                    f"{UNIT_MODELS}/test_fp8_all_gather.py",
                    f"{UNIT_MODELS}/test_nvfp4_weights.py",
                    f"{UNIT_MODELS}/test_deepseek_v41.py",
                ),
                models=("deepseek_v4", "deepseek_v41"),
            ),
            Group(
                "b200-mxfp8",
                gpus=2,
                gpu="B200",
                paths=(
                    "tests/unit/train/test_compile.py::test_compiles_fullgraph[qwen3_moe-ep2-torch-mxfp8]",
                    "tests/unit/train/test_compile.py::test_compiles_fullgraph[qwen3_moe-ep2-torch_mxfp8-mxfp8]",
                ),
                models=("qwen3_moe",),
            ),
        ),
    ),
    "parallel": Suite(
        marker="gpu",
        groups=(Group("invariance", gpus=4, paths=("tests/regression/test_parallel_invariance.py",)),),
    ),
    # Every architecture from four trainer GPUs to four engine GPUs, in several layouts
    "modelexpress": Suite(
        marker="gpu",
        groups=(
            Group("hopper", **MULTI_GPU),
            Group("blackwell", gpu="B200", **MULTI_GPU),
        ),
    ),
}


def module_name(file: str) -> str | None:
    """The module a file of the repo is, whether or not it exists."""
    for root in SOURCE_ROOTS:
        if not file.endswith(".py") or not (root == "" or file.startswith(f"{root}/")):
            continue
        parts = Path(file).relative_to(root).with_suffix("").parts
        return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
    return None


@cache
def tracked_files() -> list[str]:
    """The repo's tracked files."""
    command = ["git", "ls-files"]
    return subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines()


@cache
def modules() -> dict[str, str]:
    """The repo's modules and their files."""
    files = {}
    for root in SOURCE_ROOTS:
        for pattern in ("tests/**/*.py", "tools/**/*.py") if not root else ("**/*.py",):
            for path in (REPO / root).glob(pattern):
                file = path.relative_to(REPO).as_posix()
                files.setdefault(module_name(file), file)
    return files


@cache
def entry_points() -> tuple[dict[str, str], set[str]]:
    """The modules of the console scripts, by script, and those vLLM loads as plugins."""
    text = (REPO / "pyproject.toml").read_text()
    scripts, plugins = (
        text.split(f"[project.{table}]\n")[1].split("\n[")[0]
        for table in ("scripts", 'entry-points."vllm.general_plugins"')
    )
    pattern = re.compile(r'^([\w-]+) = "([\w.]+):\w+"', re.MULTILINE)
    return dict(pattern.findall(scripts)), {module for _, module in pattern.findall(plugins)}


def is_under(module: str, packages: tuple[str, ...]) -> bool:
    return any(module == package or module.startswith(f"{package}.") for package in packages)


def imports(tree: ast.AST, lazy: bool) -> Iterator[ast.Import | ast.ImportFrom]:
    """The import statements that run when the module is imported, and with `lazy` those in its functions."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            yield node
        elif isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            continue
        elif lazy or not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            yield from imports(node, lazy)


@cache
def uses(module: str) -> tuple[frozenset[str], frozenset[str], frozenset[str], bool]:
    """The repo's modules that `module` imports or launches, and the other things it names: files, third-party
    packages, and modules that do not exist, such as one a change deletes. Then the modules of the `python -m`
    commands it holds, such as a component config's, and whether it starts a run with one of the repo's scripts."""
    path = REPO / modules()[module]
    tree = ast.parse(path.read_text())
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found, other = {package}, set()
    for node in imports(tree, lazy=True):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            parents = package.split(".")
            prefix = parents[: len(parents) - node.level + 1] if node.level else []
            base = ".".join([*prefix, *([node.module] if node.module else [])])
            names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
        found.update(names)
        other |= {names[0], names[0].split(".")[0]}
    scripts, plugins = entry_points()
    if "vllm.plugins" in other:
        found |= plugins
    launched, starts_run, commands = set(), False, set()
    for node in ast.walk(tree):
        head = [getattr(item, "value", None) for item in node.elts[:2]] if isinstance(node, ast.List) else []
        if head == ["uv", "run"]:
            # A test's command: its script starts the component processes, and vLLM loads the plugins
            script = scripts.get(getattr(node.elts[2], "value", None))
            if script is not None:
                found |= {script, *plugins, *(name for name in scripts.values() if is_under(name, (COMPONENTS,)))}
                starts_run = True
        elif head == ["python", "-m"]:
            # A process a run starts. Only the tests that start a run use its modules.
            commands |= {id(item) for item in node.elts}
            launched |= {item.value for item in node.elts if isinstance(item, ast.Constant)}
        elif id(node) in commands:
            continue
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # A module or a class by its path, or a file of the repo, such as a script a test runs
            found |= {node.value, node.value.rpartition(".")[0], module_name(node.value)} - {None}
            if "/" in node.value and len(node.value) < 200 and "\n" not in node.value:
                other.add(node.value)
        elif isinstance(node, ast.JoinedStr):
            # A module or a file named at run time: f"prime_rl.trainer.{entrypoint}.train", f"configs/{name}.toml"
            is_path = isinstance(node.values[0], ast.Constant) and "/" in node.values[0].value
            parts = [
                re.escape(part.value)
                if isinstance(part, ast.Constant)
                else re.escape(module)
                if ast.unparse(part.value) == "__name__"
                else r"[^/]+"
                if is_path
                else r"\w+"
                for part in node.values
            ]
            pattern = re.compile("".join(parts))
            if pattern.pattern.startswith(r"prime_rl\."):
                found |= {name for name in modules() if pattern.fullmatch(name)}
            elif is_path:
                other |= {file for file in tracked_files() if pattern.fullmatch(file)}
            if pattern.pattern.startswith(r"prime_rl\.") or is_path:
                # Kept to select the groups when a change deletes a file the pattern names
                other.add(pattern)
    # pytest puts a test's folder on the path, for imports such as `from tiny_models import ...`
    found |= {f"{package}.{name}" for name in other if isinstance(name, str)}
    other |= {name for name in found - modules().keys() if re.fullmatch(r"[\w.]+", name)}
    return frozenset(found & modules().keys()), frozenset(other), frozenset(launched & modules().keys()), starts_run


def used_by(test_files: set[str], models: tuple[str, ...] | None) -> tuple[set[str], set[str]]:
    """The files of the repo's modules the tests use, and the other things those modules name."""
    names = {file: module for module, file in modules().items()}
    conftests = {
        (parent / "conftest.py").as_posix() for file in test_files for parent in Path(file).parents
    } & names.keys()
    todo = [names[file] for file in test_files | conftests]
    seen, other, launched, starts_run = set(), set(), set(), False
    while todo or (starts_run and launched - seen):
        if not todo:
            todo, launched = list(launched - seen), set()
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        used, named, launches, starts = uses(module)
        other |= named
        launched |= launches
        starts_run |= starts
        if module == MODELS and models is not None:
            # It names every family's modeling code and loads one
            used = {name for name in used if ".modeling_" not in name or name.split(".")[3] in models}
        todo += used
    return {modules()[module] for module in seen}, other


def affects(changed: str, files: set[str], other: set[str]) -> bool:
    if any(fnmatch(changed, pattern) for pattern in COMMON_FILES):
        return True
    if any(fnmatch(changed, pattern) for pattern in IGNORED_FILES):
        return False
    if changed in files or changed in other or (module_name(changed) or "") in other.difference(modules()):
        return True
    if not (REPO / changed).exists():
        names = {changed, module_name(changed)} - {None}
        if any(isinstance(item, re.Pattern) and any(item.fullmatch(name) for name in names) for item in other):
            return True
    for submodule, package in SUBMODULES.items():
        if changed == submodule or changed.startswith(f"{submodule}/"):
            return package in other
    if changed.startswith(("src/", "packages/")) and not changed.endswith(".py"):
        # A data file belongs to the modules next to it
        return any(Path(file).parent == Path(changed).parent for file in files)
    return False


def affected(suite: Suite, changed: list[str]) -> list[Group]:
    """The suite's groups whose tests use a changed file."""
    selected = []
    for group in suite.groups:
        files, other = used_by(suite.test_files(group), group.models)
        if any(affects(file, files, other) for file in changed):
            selected.append(group)
    return selected


def changed_files(base: str) -> list[str]:
    # Without rename detection, a moved file counts at its old place too
    command = ["git", "diff", "--name-only", "--no-renames", base, "HEAD"]
    return subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument(
        "--base", help="Select the groups the changes since this commit can break. Default: every group"
    )
    args = parser.parse_args()
    suite = SUITES[args.suite]
    selected = affected(suite, changed_files(args.base)) if args.base else suite.groups
    groups = {}
    for group in selected:
        groups.setdefault(group.gpu, []).append(group.name)
    print(json.dumps([{"gpu": gpu, "groups": ",".join(names)} for gpu, names in groups.items()]))
