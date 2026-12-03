"""Clef-Flash SFT end to end on a tiny release: training with validation, a resume, the export, and vLLM reading the
export as the trainer does."""

import base64
import json
import math
from io import BytesIO
from pathlib import Path
from typing import Callable

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.checkpoint import load as dcp_load
from transformers import AutoTokenizer

from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer.model import get_model, resolve_auto_attn
from prime_rl.trainer.models.qwen3_5.clef_joint_schema import JOINT_HEAD_WEIGHTS
from prime_rl.trainer.models.qwen3_5.modeling_clef_flash import HEAD, load_joint_head
from prime_rl.trainer.sft.clef_flash.prompt import ClefFlashPrompt, parse_questions
from tests.conftest import ProcessResult
from tests.unit.train.models.qwen3_5.clef_flash_release import JOINT_HEAD_CONFIG, tiny_config, write_release
from tests.utils import check_no_error, convert_checkpoint

pytestmark = [pytest.mark.slow, pytest.mark.gpu]

CONFIGS = Path("tests/integration/configs/clef-flash-sft")
TIMEOUT = 600  # 10 minutes
STEPS = [1, 2, 3, 4]
VALIDATION_STEPS = [2, 4]
RESUME_STEP = 2
# Both sides run the head in bf16, after backbones with different kernels
MAX_PROBABILITY_DIFFERENCE = 0.05
QUESTIONS = {
    "outage": {"type": "noul", "instructions": "Is a service down?", "criteria": {"true": "A service is down."}},
    "team": {"type": "choice", "instructions": "Who handles it?", "criteria": {"technical": "Bugs", "billing": None}},
    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["Can wait", "This week", "Today"]},
}
# vLLM reads a prompt and its schema here and writes the probabilities it serves for each option
VLLM_READ = """
import json
import sys
from pathlib import Path

from vllm import LLM, PoolingParams
from vllm.inputs import TokensPrompt

model, requests, output = sys.argv[1:]
requests = json.loads(Path(requests).read_text())
llm = LLM(
    model=model,
    runner="pooling",
    dtype="bfloat16",
    enforce_eager=True,
    max_model_len=2048,
    max_num_seqs=len(requests),
    kv_cache_memory_bytes=256 * 2**20,
    limit_mm_per_prompt={"image": 0, "video": 0},
)
outputs = llm.encode(
    [TokensPrompt(prompt_token_ids=request["prompt"]) for request in requests],
    [PoolingParams(task="token_classify", extra_kwargs={"joint_schema": request["schema"]}) for request in requests],
    pooling_task="token_classify",
    use_tqdm=False,
)
Path(output).write_text(json.dumps([output.outputs.data.tolist() for output in outputs]))
"""


def servable_config():
    """The fixture's tiny config, with the head sizes that the attention and linear-attention kernels of the trainer
    and of vLLM take on Hopper."""
    config = tiny_config()
    config.text_config.head_dim = 64
    config.text_config.linear_key_head_dim = 128
    config.text_config.linear_value_head_dim = 128
    config.vision_config.hidden_size = 128
    config.vision_config.intermediate_size = 256
    return config


def image(i: int) -> str:
    """A small image as a data URL."""
    buffer = BytesIO()
    Image.new("RGB", (64, 64 + 32 * (i % 3)), (i % 256, 128, 0)).save(buffer, "PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def records(split: str, count: int, images: bool) -> list[dict]:
    """Clef records with some questions labelled hard, some soft and some not at all. With ``images``, half of them
    have one or two images."""
    return [
        {
            "id": f"{split}-{i}",
            "state": json.dumps({"ticket": f"Checkout fails for order {i} ({split}).", "plan": ["free", "pro"][i % 2]}),
            "questions": json.dumps(QUESTIONS),
            "label": json.dumps({"outage": i % 2 == 0, "urgency": i % 3}),
            "soft_label": json.dumps({"team": {"technical": 0.75, "billing": 0.25}} if i % 4 else {}),
            **({"images": json.dumps([image(i)] * (i % 4 % 3))} if images else {}),
        }
        for i in range(count)
    ]


def metrics(run_dir: Path) -> dict[int, dict]:
    """The run's logged metrics by step. The file monitor leaves out values that are not finite."""
    steps = {}
    for path in run_dir.rglob("metrics.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("step") is not None:
                steps.setdefault(row["step"], {}).update(row)
    return steps


@pytest.fixture(scope="module", params=["text", "images"])
def images(request: pytest.FixtureRequest) -> bool:
    return request.param == "images"


@pytest.fixture(scope="module")
def run_name(images: bool) -> str:
    return "clef-flash-sft-images" if images else "clef-flash-sft"


@pytest.fixture(scope="module")
def run_dir(output_dir: Path, run_name: str) -> Path:
    return output_dir / run_name


@pytest.fixture(scope="module")
def wandb_name(branch_name: str, run_name: str) -> str:
    return f"test-{run_name}:{branch_name}"


@pytest.fixture(scope="module")
def release(output_dir: Path) -> Path:
    """A tiny Clef-Flash release, laid out as Cloudflare/clef-flash is, with the head sizes of ``servable_config``."""
    path = output_dir / "clef-flash-release"
    write_release(path, servable_config())
    # Logit scales of 30, so the head's probabilities are far from uniform and an option out of order shows
    head = load_file(path / JOINT_HEAD_WEIGHTS)
    for name in ("prior_logit_scale", "joint_logit_scale"):
        head[name] = torch.tensor(math.log(30.0), dtype=torch.bfloat16)
    save_file(head, path / JOINT_HEAD_WEIGHTS, metadata={"format": "pt"})
    return path


@pytest.fixture(scope="module")
def dataset(output_dir: Path, images: bool) -> Path:
    path = output_dir / f"clef-flash-records-{'images' if images else 'text'}"
    path.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 64), ("validation", 16)):
        rows = records(split, count, images)
        (path / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.fixture(scope="module")
def sft_command(
    release: Path, dataset: Path, images: bool, wandb_project: str, output_dir: Path
) -> Callable[..., list[str]]:
    def command(run_name: str, wandb_name: str, *args: str) -> list[str]:
        configs = ["start.toml", *(["images.toml"] if images else [])]
        return [
            "uv",
            "run",
            "sft",
            *[arg for config in configs for arg in ("@", (CONFIGS / config).as_posix())],
            "--model.name",
            release.as_posix(),
            "--data.source",
            json.dumps([{"name": "records", "dataset": dataset.as_posix()}]),
            "--val.data.source",
            json.dumps([{"name": "records", "dataset": dataset.as_posix(), "split": "validation"}]),
            "--deployment.num-train-gpus",
            "2",
            "--monitors.wandb.project",
            wandb_project,
            "--monitors.wandb.name",
            wandb_name,
            "--output-dir",
            output_dir.as_posix(),
            "--run.name",
            run_name,
            *args,
        ]

    return command


@pytest.fixture(scope="module")
def sft_process(
    run_process: Callable[..., ProcessResult], sft_command: Callable[..., list[str]], run_name: str, wandb_name: str
) -> ProcessResult:
    return run_process(sft_command(run_name, wandb_name, "--clean"), timeout=TIMEOUT)


@pytest.fixture(scope="module")
def resume_dir(output_dir: Path, run_name: str) -> Path:
    return output_dir / f"{run_name}-resume"


@pytest.fixture(scope="module")
def resume_process(
    sft_process: ProcessResult,
    run_process: Callable[..., ProcessResult],
    sft_command: Callable[..., list[str]],
    run_dir: Path,
    resume_dir: Path,
    wandb_name: str,
) -> ProcessResult:
    """A second run that resumes the first one's checkpoint of step 2 and trains steps 3 and 4 again."""
    if sft_process.returncode != 0:
        pytest.skip("The first run failed")
    step_dir = run_dir / "checkpoints" / f"step_{RESUME_STEP}"
    command = sft_command(resume_dir.name, f"{wandb_name}-resume", "--resume.dir", step_dir.as_posix())
    return run_process(command, timeout=TIMEOUT)


@pytest.fixture(scope="module")
def export(sft_process: ProcessResult, run_dir: Path) -> Path:
    if sft_process.returncode != 0:
        pytest.skip("The run failed")
    step_dir = run_dir / "checkpoints" / f"step_{STEPS[-1]}"
    convert_checkpoint("dcp_to_bf16", step_dir)
    return step_dir / "weights"


def test_no_error(sft_process: ProcessResult, run_dir: Path):
    check_no_error(sft_process, run_dir)


def test_steps_and_validations_log_finite_clef_metrics(sft_process: ProcessResult, run_dir: Path):
    assert sft_process.returncode == 0
    logged = metrics(run_dir)
    for step in STEPS:
        for name in ("loss/mean", "loss/ce", "loss/brier", "loss/accuracy"):
            assert math.isfinite(logged[step][name]), (step, name)
        assert 0 <= logged[step]["loss/accuracy"] <= 1
    for step in VALIDATION_STEPS:
        for name in ("val/loss", "val/ce", "val/brier", "val/accuracy"):
            assert math.isfinite(logged[step][name]), (step, name)
    assert not [name for row in logged.values() for name in row if name.endswith("/perplexity")]


def test_the_step_directory_holds_the_stock_config_and_the_head_config(sft_process: ProcessResult, run_dir: Path):
    assert sft_process.returncode == 0
    step_dir = run_dir / "checkpoints" / f"step_{STEPS[-1]}"
    config = json.loads((step_dir / "config.json").read_text())
    assert config["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert "joint_head_config" not in config
    assert json.loads((step_dir / "joint_head_config.json").read_text()) == JOINT_HEAD_CONFIG


def test_a_resume_from_step_2_trains_steps_3_and_4_as_the_first_run(
    resume_process: ProcessResult, run_dir: Path, resume_dir: Path
):
    """The resumed run restores the weights, the head, the optimizer and the data order of step 2, so it repeats the
    first run's losses. Validation at step 4 reads the weights after step 3."""
    check_no_error(resume_process, resume_dir)
    first, resumed = metrics(run_dir), metrics(resume_dir)
    assert [step for step in sorted(resumed) if "loss/mean" in resumed[step]] == STEPS[RESUME_STEP:]
    for step in STEPS[RESUME_STEP:]:
        assert math.isclose(resumed[step]["loss/mean"], first[step]["loss/mean"], rel_tol=1e-2), step
    assert math.isclose(resumed[STEPS[-1]]["val/loss"], first[STEPS[-1]]["val/loss"], rel_tol=1e-2)


def test_the_export_has_the_release_layout(export: Path, release: Path):
    config = json.loads((export / "config.json").read_text())
    assert config["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert "joint_head_config" not in config
    assert json.loads((export / "joint_head_config.json").read_text()) == JOINT_HEAD_CONFIG

    head, released_head = load_file(export / JOINT_HEAD_WEIGHTS), load_file(release / JOINT_HEAD_WEIGHTS)
    assert {name: (tensor.shape, tensor.dtype) for name, tensor in head.items()} == {
        name: (tensor.shape, tensor.dtype) for name, tensor in released_head.items()
    }
    assert any(not torch.equal(head[name], released_head[name]) for name in head), "the head did not train"

    index = json.loads((export / "model.safetensors.index.json").read_text())["weight_map"]
    released_index = json.loads((release / "model.safetensors.index.json").read_text())["weight_map"]
    assert index.keys() == released_index.keys()
    assert JOINT_HEAD_WEIGHTS not in index.values()
    for file in ("processor_config.json", "tokenizer_config.json", "generation_config.json"):
        assert (export / file).is_file(), file


def vllm_requests(tokenizer) -> list[dict]:
    """The prompts and schemas of validation records, rendered as vLLM renders their requests."""
    prompt = ClefFlashPrompt(tokenizer)
    requests = []
    for record in records("validation", 4, images=False):
        questions = parse_questions(json.loads(record["questions"]), prompt.limits())
        ids, schema, _ = prompt.encode(questions, prompt.render_state(json.loads(record["state"])))
        requests.append({"prompt": ids, "schema": schema})
    return requests


@torch.no_grad()
def trainer_probabilities(weights: Path, requests: list[dict]) -> list[torch.Tensor]:
    """Each question's softmax over the trainer's option logits, with the requests packed into one row as in
    training."""
    config = ModelConfig(name=weights.as_posix(), compile=None, ac=None)
    resolve_auto_attn(config)
    model = get_model(config, dtype=torch.bfloat16)
    model.to_empty(device="cuda")
    model.init_buffers_post_meta()
    backbone = {name: tensor for name, tensor in model.state_dict().items() if not name.startswith(HEAD)}
    dcp_load(backbone, storage_reader=HuggingFaceStorageReader(path=weights.as_posix()), no_dist=True)
    load_joint_head(model, weights)

    lengths = [len(request["prompt"]) for request in requests]
    input_ids = torch.tensor([[token for request in requests for token in request["prompt"]]], device="cuda")
    position_ids = torch.cat([torch.arange(length) for length in lengths])[None].cuda()
    clef = [
        {"id": str(i), "len": length, "joint_schema": request["schema"]}
        for i, (length, request) in enumerate(zip(lengths, requests))
    ]
    logits = model(input_ids, position_ids, seq_lens=torch.tensor(lengths, device="cuda"), clef=clef)
    counts = [count for request in requests for count in request["schema"]["option_counts"]]
    return [question.softmax(0).cpu() for question in logits.split(counts)]


def test_vllm_serves_the_export_as_the_trainer_reads_it(
    export: Path, images: bool, run_process: Callable[..., ProcessResult], tmp_path: Path
):
    if images:
        pytest.skip("The text run's export covers the head; vLLM reads it on text prompts")
    requests = vllm_requests(AutoTokenizer.from_pretrained(export))
    requests_path, output_path = tmp_path / "requests.json", tmp_path / "probabilities.json"
    requests_path.write_text(json.dumps(requests))
    # vLLM runs in its own process, which has not registered the trainer's config classes
    paths = [path.as_posix() for path in (export, requests_path, output_path)]
    served = run_process(
        ["uv", "run", "python", "-c", VLLM_READ, *paths], env={"VLLM_NO_USAGE_STATS": "1"}, timeout=TIMEOUT
    )
    assert served.returncode == 0, f"vLLM failed ({served})"
    probabilities = json.loads(output_path.read_text())

    counts = [request["schema"]["option_counts"] for request in requests]
    assert [len(row) for row in probabilities] == [sum(count) for count in counts]
    served_questions = [
        question for row, count in zip(probabilities, counts) for question in torch.tensor(row).split(count)
    ]
    trained_questions = trainer_probabilities(export, requests)
    assert len(served_questions) == len(trained_questions)
    for question, (served, trained) in enumerate(zip(served_questions, trained_questions)):
        difference = (served - trained).abs().max().item()
        assert difference <= MAX_PROBABILITY_DIFFERENCE, f"question {question}: {served} vs {trained}"
