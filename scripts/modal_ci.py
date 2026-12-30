"""Run prime-rl's GPU test suites on Modal: one container per GPU type, and more for each group that needs its own.

    uvx modal run scripts/modal_ci.py --suite tiny|full|parallel [--groups name,name]

Most of a test's time goes into imports and compiles on the CPU, so the suite's groups (`scripts/gpu_ci.py`) run side by
side on the same GPUs, as many as fit the GPU memory.

The image installs the third-party dependencies from uv.lock and every pyproject.toml, then the local packages
(packages/ and the deps/ submodules) as editable installs. The source, tests and configs are added when a container
starts, so a code change does not rebuild the image. The compile caches (Triton, Inductor, vLLM, FlashInfer, TileLang,
C++ extensions) persist in a Modal Volume, keyed by the locked compile stack (`COMPILE_STACK`), the container and the
suite, and so does the Hugging Face Hub cache (the models and datasets the tests download), keyed by the suite.
"""

import asyncio
import contextlib
import hashlib
import io
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import modal
from gpu_ci import SUITES, Group, Suite

REPO = Path(__file__).resolve().parent.parent
REMOTE_REPO = "/repo"
CACHE = "/cache"
OUTPUTS = "/tmp/outputs"
IGNORE = ["**/.git", "**/.venv", "**/__pycache__", "**/*.pyc"]
# The packages that write the compile caches. Each cache keys its entries by what it compiles and the compiler's
# version, so other dependency bumps keep the caches warm: cold caches slow the full suite from ~10 min to over 45 min.
COMPILE_STACK = ("torch", "triton", "vllm", "tilelang", "nvidia-cuda-nvcc")
# Jobs that run at once while the compile caches are cold
COLD_MAX_RUNNING = 8


def tracked_files(*paths: str) -> list[str]:
    """The files git tracks under `paths`, including those of initialized submodules."""
    command = ["git", "ls-files", "-z", "--recurse-submodules", "--", *paths]
    return subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\0")[:-1]


def staged(name: str, paths: list[str]) -> Path:
    """Copies of repo files with the modes git checks out. Image layers are keyed by file content and mode, so a
    local checkout (any umask, untracked files) and CI build the same layers."""
    root = Path(STAGING.name, name)
    for path in paths:
        source, target = REPO / path, root / path
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o755 if source.stat().st_mode & 0o100 else 0o644)
    return root


# The container imports this file too, without building the image
if modal.is_local():
    STAGING = tempfile.TemporaryDirectory(prefix="modal-ci-")
    manifests = staged(
        "manifests",
        [
            path
            for path in tracked_files("pyproject.toml", "uv.lock", "packages", "deps")
            if path.endswith(("pyproject.toml", "uv.lock"))
        ],
    )
    local_packages = staged("local-packages", tracked_files("README.md", "packages", "deps"))
else:
    manifests = local_packages = Path()

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04@sha256:8b2705ea7a8653ad3451b46ab835eced92d77b44e671b9cf3ad4f95fbb2efe5e",
        add_python="3.12",
    )
    .apt_install("git", "build-essential")
    .dockerfile_commands("COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /uvx /usr/local/bin/")
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "UV_PROJECT_ENVIRONMENT": "/opt/venv",
            "UV_PYTHON_PREFERENCE": "only-system",
            "UV_LINK_MODE": "copy",
        }
    )
    .workdir(REMOTE_REPO)
    .add_local_dir(manifests, REMOTE_REPO, copy=True)
    # uv cannot check the lock without the local sources, which also lack their git versions here; the CPU tests
    # job runs `uv sync --locked`
    .run_commands("uv sync --frozen --all-extras --all-packages --no-install-local --compile-bytecode --no-cache")
    # The integration tests' dashboard smoke test drives the headless Chromium of the locked playwright version
    .run_commands("/opt/venv/bin/playwright install --with-deps --only-shell chromium")
    .add_local_dir(local_packages, REMOTE_REPO, copy=True)
    # hatchling puts src/ on the path only if it finds a module there; the source is added when a container starts.
    # Modal's builder sets UV_COMPILE_BYTECODE=1, which would recompile the whole venv in this layer.
    .run_commands(
        "mkdir -p src/prime_rl && touch src/prime_rl/_stub.py"
        " && UV_COMPILE_BYTECODE=0 uv sync --frozen --all-extras --all-packages --no-cache"
        " && rm src/prime_rl/_stub.py"
    )
)
for directory in ("src", "tests", "dev", "recipes", "tools", "scripts"):
    image = image.add_local_dir(REPO / directory, f"{REMOTE_REPO}/{directory}", ignore=IGNORE)
image = image.add_local_python_source("gpu_ci")

app = modal.App("prime-rl-ci", image=image)
cache = modal.Volume.from_name("prime-rl-ci-cache", create_if_missing=True)


def restore_cache(archive: Path, target: Path) -> set[Path]:
    """Unpack a cache from the Volume. Returns the files it holds."""
    target.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        subprocess.run(["tar", "-xf", archive, "-C", target], check=True)
    return cached_files(target)


def save_cache(archive: Path, target: Path, restored: set[Path]) -> None:
    """Repack a cache into the Volume if the run added files to it."""
    if cached_files(target) <= restored:
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(f"{archive.name}.partial")
    # A process a test left behind can still be writing; tar then exits with 1 and archives what it read
    command = ["tar", "-cf", partial, "--warning=no-file-changed", "-C", target, "."]
    if subprocess.run(command).returncode not in (0, 1):
        print(f"Could not save the cache {archive}")
        return
    partial.replace(archive)


def cached_files(root: Path) -> set[Path]:
    return {path.relative_to(root) for path in root.rglob("*") if path.is_file()}


@dataclass
class Job:
    """A pytest process: one shard of a group."""

    name: str
    pytest_args: list[str]
    gpus: int
    vram: int
    timeout: int
    exit_code: int | None = None
    seconds: float = 0.0


def jobs_of(suite: Suite, group: Group) -> list[Job]:
    jobs = []
    for shard in range(1, group.shards + 1):
        name, args = group.name, suite.pytest_args(group)
        if group.shards > 1:
            name, args = f"{name}-{shard}", [*args, "--shard", f"{shard}/{group.shards}"]
        jobs.append(Job(name, args, group.gpus, group.vram, group.timeout * 60))
    return jobs


def container_timeout(jobs: list[Job]) -> int:
    """Seconds that cover a cold run of the jobs and its setup. A cold run starts at most `COLD_MAX_RUNNING` jobs at
    once, and a greedy schedule on that many slots ends within sum / slots + max of the job timeouts."""
    slots = min(len(jobs), COLD_MAX_RUNNING)
    timeouts = [job.timeout for job in jobs]
    return int(sum(timeouts) / slots + max(timeouts)) + 15 * 60


def run_job(job: Job, gpus: list[int], port_offset: int, env: dict[str, str]) -> None:
    outputs = Path(OUTPUTS, job.name)
    outputs.mkdir(parents=True)
    env = env | {
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
        "PYTEST_OUTPUT_DIR": str(outputs),
        "TEST_PORT_OFFSET": str(port_offset),
    }
    started = time.time()
    with open(outputs / "pytest.log", "w") as log:
        process = subprocess.Popen(
            ["uv", "run", "pytest", *job.pytest_args, "-vv", "--durations=0", f"--basetemp=/tmp/pytest-{job.name}"],
            cwd=REMOTE_REPO,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        timer = threading.Timer(job.timeout, os.killpg, (process.pid, signal.SIGKILL))
        timer.start()
        for line in process.stdout:
            print(f"[{job.name}] {line}", end="", flush=True)
            log.write(line)
        job.exit_code = process.wait()
        timer.cancel()
    # Processes the tests left behind would hold GPU memory and write to the caches
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    job.seconds = time.time() - started


def gpu_memory(field: str) -> list[float]:
    """`memory.free` or `memory.used` of each GPU, in GiB. Modal's sandbox hides which process holds the memory."""
    query = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    return [int(mib) / 1024 for mib in subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()]


def record_peaks(peaks: list[float], done: threading.Event) -> None:
    while not done.wait(2):
        peaks[:] = map(max, peaks, gpu_memory("memory.used"))


def run_jobs(jobs: list[Job], env: dict[str, str], max_running: int) -> list[float]:
    """Run the jobs side by side, at most `max_running` at once, each as soon as its GPU memory is free: the memory the
    running jobs did not reserve (`Group.vram`), and the memory the GPU reports free. The first jobs start first.
    Returns the peak GiB used on each GPU."""
    free = [gib - 4 for gib in gpu_memory("memory.free")]
    peaks = [0.0] * len(free)
    waiting, changed, done = list(jobs), threading.Condition(), threading.Event()
    threading.Thread(target=record_peaks, args=(peaks, done), daemon=True).start()

    def work(job: Job, gpus: list[int], port_offset: int) -> None:
        run_job(job, gpus, port_offset, env)
        with changed:
            for gpu in gpus:
                free[gpu] += job.vram
            changed.notify()

    threads = []
    with changed:
        while waiting:
            reported = gpu_memory("memory.free")
            for job in list(waiting):
                if sum(thread.is_alive() for thread in threads) >= max_running:
                    break
                # The freest first: an RL run puts its inference, the larger part, on its first GPU
                gpus = sorted(range(len(free)), key=lambda gpu: -min(free[gpu], reported[gpu]))[: job.gpus]
                if all(min(free[gpu], reported[gpu] - 4) >= job.vram for gpu in gpus):
                    waiting.remove(job)
                    for gpu in gpus:
                        free[gpu] -= job.vram
                    threads.append(threading.Thread(target=work, args=(job, gpus, 2 * len(threads))))
                    threads[-1].start()
                    # Let the job allocate before the reported memory counts it
                    reported = [gib - job.vram if gpu in gpus else gib for gpu, gib in enumerate(reported)]
            if waiting:
                changed.wait(10)
    for thread in threads:
        thread.join()
    done.set()
    return peaks


@app.function(
    volumes={CACHE: cache},
    secrets=[modal.Secret.from_name("prime-rl-ci")],
    # Otherwise a suite can run in the container another one just finished in, with its outputs and caches
    single_use_containers=True,
)
def run_groups(
    jobs: list[Job], container: str, suite: str, stack_hash: str, ref_name: str
) -> tuple[list[Job], list[float], bytes, float, float]:
    """Run the jobs. Returns them with their results, the peak GiB used per GPU, a tarball of their logs, and the start
    time and duration."""
    started = time.time()
    compile_cache = Path("/root/.cache/compile")
    hub_cache = Path("/root/.cache/huggingface/hub")
    # A Volume reads small files slowly (50 ms to 0.5 s each, by region), so each cache moves as one tar file. Hub
    # downloads are slow or fail in some regions, and the Hub cache depends on neither the compile stack nor the GPU.
    archives = {
        compile_cache: Path(CACHE, f"{stack_hash}-{container}", f"{suite}.tar"),
        hub_cache: Path(CACHE, "huggingface", f"{suite}.tar"),
    }
    restored = {target: restore_cache(archive, target) for target, archive in archives.items()}
    for kind in ("triton", "inductor", "vllm", "flashinfer", "tilelang", "torch_extensions"):
        (compile_cache / kind).mkdir(exist_ok=True)
    # The rl and sft launchers pin these caches to /tmp paths (prime_rl/utils/process.py)
    os.symlink(compile_cache / "triton", f"/tmp/triton-{os.getuid()}")
    os.symlink(compile_cache / "vllm", f"/tmp/.vllm-cache-{os.getuid()}")
    os.symlink(compile_cache / "flashinfer", f"/tmp/.flashinfer-cache-{os.getuid()}")
    # Modal's PYTHONPATH points at its own client packages
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env |= {
        "UV_NO_SYNC": "1",
        "WANDB_MODE": "offline",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "GITHUB_REF_NAME": ref_name,
        "TRITON_CACHE_DIR": f"{compile_cache}/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{compile_cache}/inductor",
        "VLLM_CACHE_ROOT": f"{compile_cache}/vllm",
        "FLASHINFER_WORKSPACE_BASE": f"{compile_cache}/flashinfer",
        "TILELANG_CACHE_DIR": f"{compile_cache}/tilelang",
        # The CPU AdamW of full offload is a C++ extension built on first use
        "TORCH_EXTENSIONS_DIR": f"{compile_cache}/torch_extensions",
        "HF_HUB_CACHE": str(hub_cache),
    }
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    region = os.environ.get("MODAL_REGION")
    print(f"{', '.join(gpus.stdout.splitlines())} in {region}; caches restored in {time.time() - started:.0f}s")
    # Cold compile caches make every job compile on the CPU, and the jobs' own timeouts assume their share of it
    warm = bool(restored[compile_cache])
    peaks = run_jobs(jobs, env, max_running=len(jobs) if warm else COLD_MAX_RUNNING)
    for target, archive in archives.items():
        save_cache(archive, target, restored[target])
    cache.commit()

    artifacts = io.BytesIO()
    with tarfile.open(fileobj=artifacts, mode="w:gz") as tar:
        for path in Path(OUTPUTS).rglob("*.log"):
            if not path.is_symlink():
                tar.add(path, arcname=path.relative_to(OUTPUTS))
    return jobs, peaks, artifacts.getvalue(), started, time.time() - started


@app.local_entrypoint()
async def main(suite: str = "tiny", groups: str = ""):
    """`groups`: run only the suite's groups of these names, separated by commas."""
    lock = tomllib.loads((REPO / "uv.lock").read_text())
    stack = sorted(f"{p['name']}=={p['version']}" for p in lock["package"] if p["name"] in COMPILE_STACK)
    stack_hash = hashlib.sha256("\n".join(stack).encode()).hexdigest()[:16]
    ref_name = os.environ.get("GITHUB_REF_NAME", "local")
    artifacts_dir = REPO / "outputs" / "modal-ci"
    test_suite = SUITES[suite]
    by_name = {group.name: group for group in test_suite.groups}
    by_container = {}
    for group in [by_name[name] for name in groups.split(",")] if groups else test_suite.groups:
        for index, job in enumerate(jobs_of(test_suite, group)):
            container = group.gpu
            if group.containers:
                container += f"-{group.name}"
            if group.containers > 1:
                container += f"-{index % group.containers + 1}"
            by_container.setdefault(container, (group.gpu, []))[1].append(job)

    async def run(container: str, gpu: str, jobs: list[Job]) -> tuple[list[Job], list[float], float, float]:
        fn = run_groups.with_options(
            gpu=f"{gpu}:{max(job.gpus for job in jobs)}",
            # Billed by use above the request
            cpu=(16.0, 64.0),
            memory=65536,
            timeout=container_timeout(jobs),
        )
        spawned = time.time()
        jobs, peaks, artifacts, started, duration = await fn.remote.aio(jobs, container, suite, stack_hash, ref_name)
        with tarfile.open(fileobj=io.BytesIO(artifacts)) as tar:
            tar.extractall(artifacts_dir, filter="data")
        return jobs, peaks, started - spawned, duration

    if artifacts_dir.exists():
        shutil.rmtree(artifacts_dir)
    artifacts_dir.mkdir(parents=True)
    results = await asyncio.gather(
        *(run(container, *selected) for container, selected in by_container.items()), return_exceptions=True
    )
    failed = False
    for container, result in zip(by_container, results):
        if isinstance(result, BaseException):
            failed = True
            print(f"\n{container}: error: {result!r}")
            continue
        jobs, peaks, startup, duration = result
        failed |= any(job.exit_code != 0 for job in jobs)
        gpus = max(job.gpus for job in jobs)
        peak = ", ".join(f"{gib:.0f}" for gib in peaks)
        print(f"\n{container}, {gpus} GPUs: startup {startup:.0f}s, run {duration:.0f}s, peak GPU memory {peak} GiB")
        for job in jobs:
            status = "passed" if job.exit_code == 0 else f"exit {job.exit_code}"
            print(f"  {job.name:<24}{status:<10}{job.seconds:>6.0f}s")
    print(f"Suite {suite}: {'failed' if failed else 'passed'}. Logs: {artifacts_dir}")
    if failed:
        sys.exit(1)
