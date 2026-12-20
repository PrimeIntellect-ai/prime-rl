import json
import math

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.checkpoint import load as dcp_load
from transformers import AutoTokenizer

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.model import get_model, resolve_auto_attn
from prime_rl.trainer.models.qwen3_5.modeling_clef_flash import HEAD, load_joint_head
from prime_rl.trainer.sft.clef_flash.prompt import ClefFlashPrompt, parse_questions
from tests.unit.train.models.qwen3_5.clef_flash_release import QUESTIONS, tiny_config, write_release
from tests.utils import check_no_error, convert_checkpoint

pytestmark = [pytest.mark.slow, pytest.mark.gpu]

RUN = "clef-flash-sft"
ARGS = (
    "--max-steps 4 --ckpt.interval 2 --val.interval 2 --clef.brier-weight 0.5 --optim.lr 1e-4 --data.batch-size 4 "
    "--data.seq-len 2048 --val.data.seq-len 2048 --deployment.num-train-gpus 2"
).split()
VLLM_READ = """
import json, sys
from vllm import LLM, PoolingParams
from vllm.inputs import TokensPrompt

model, requests, output = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
llm = LLM(model, runner="pooling", dtype="bfloat16", enforce_eager=True, max_model_len=2048, max_num_seqs=len(requests),
          kv_cache_memory_bytes=2**28, limit_mm_per_prompt={"image": 0, "video": 0})
prompts = [TokensPrompt(prompt_token_ids=ids) for ids, _ in requests]
params = [PoolingParams(task="token_classify", extra_kwargs={"joint_schema": schema}) for _, schema in requests]
outputs = llm.encode(prompts, params, pooling_task="token_classify", use_tqdm=False)
json.dump([output.outputs.data.tolist() for output in outputs], open(output, "w"))
"""


def record(i: int) -> dict:
    state = {"ticket": f"Checkout fails for order {i}.", "plan": ["free", "pro"][i % 2]}
    label, soft_label = {"outage": i % 2 == 0, "urgency": i % 3}, {"team": {"technical": 0.75, "billing": 0.25}}
    row = {"state": state, "questions": QUESTIONS, "label": label, "soft_label": soft_label if i % 4 else {}}
    return {"id": f"record-{i}"} | {column: json.dumps(value) for column, value in row.items()}


def metrics(run_dir) -> dict[int, dict]:
    steps = {}
    for path in run_dir.rglob("metrics.jsonl"):
        for row in map(json.loads, path.read_text().splitlines()):
            if row.get("step") is not None:
                steps.setdefault(row["step"], {}).update(row)
    return steps


@pytest.fixture(scope="module")
def sft(run_process, output_dir, wandb_project, branch_name):
    # The head sizes that the trainer's and vLLM's attention and linear-attention kernels take on Hopper
    config, release, data = tiny_config(), output_dir / "clef-flash-release", output_dir / "clef-flash-records"
    config.text_config.update({"head_dim": 64, "linear_key_head_dim": 128, "linear_value_head_dim": 128})
    config.vision_config.update({"hidden_size": 128, "intermediate_size": 256})
    write_release(release, config)
    # Logit scales of 30, so the head's probabilities are far from uniform and an option out of order shows
    head, scales = load_file(release / "joint_head.safetensors"), ("prior_logit_scale", "joint_logit_scale")
    head |= {name: torch.tensor(math.log(30.0), dtype=torch.bfloat16) for name in scales}
    save_file(head, release / "joint_head.safetensors", metadata={"format": "pt"})
    data.mkdir(exist_ok=True)
    (data / "train.jsonl").write_text("".join(json.dumps(record(i)) + "\n" for i in range(64)))

    def run(name: str, *args: str):
        source = json.dumps([{"name": "records", "dataset": data.as_posix()}])
        sources = ["--data.source", source, "--val.data.source", source]
        wandb = ["--monitors.wandb.project", wandb_project, "--monitors.wandb.name", f"test-{name}:{branch_name}"]
        paths = ["--model.name", release.as_posix(), "--output-dir", output_dir.as_posix(), "--run.name", name]
        return run_process(["uv", "run", "sft", *ARGS, *sources, *wandb, *paths, *args], timeout=600)

    return run


@pytest.fixture(scope="module")
def first(sft):
    return sft(RUN, "--clean")


def test_the_run_logs_clef_metrics_and_a_resume_from_step_2_repeats_it(first, sft, output_dir):
    check_no_error(first, output_dir / RUN)
    logged = metrics(output_dir / RUN)
    for step in (1, 2, 3, 4):
        assert all(math.isfinite(logged[step][f"loss/{name}"]) for name in ("mean", "ce", "brier", "accuracy"))
        assert 0 <= logged[step]["loss/accuracy"] <= 1
    for step in (2, 4):
        assert all(math.isfinite(logged[step][f"val/{name}"]) for name in ("loss", "ce", "brier", "accuracy"))
    assert not [name for row in logged.values() for name in row if name.endswith("/perplexity")]

    resume = sft(f"{RUN}-resume", "--resume.dir", (output_dir / RUN / "checkpoints" / "step_2").as_posix())
    check_no_error(resume, output_dir / f"{RUN}-resume")
    resumed = metrics(output_dir / f"{RUN}-resume")
    assert [step for step in sorted(resumed) if "loss/mean" in resumed[step]] == [3, 4]
    for step in (3, 4):
        assert math.isclose(resumed[step]["loss/mean"], logged[step]["loss/mean"], rel_tol=1e-2), step
    assert math.isclose(resumed[4]["val/loss"], logged[4]["val/loss"], rel_tol=1e-2)


def test_vllm_serves_the_export_as_the_trainer_reads_it(first, run_process, output_dir, tmp_path):
    assert first.returncode == 0
    step_dir = output_dir / RUN / "checkpoints" / "step_4"
    convert_checkpoint("dcp_to_bf16", step_dir)
    export, release = step_dir / "weights", output_dir / "clef-flash-release"
    head, released = load_file(export / "joint_head.safetensors"), load_file(release / "joint_head.safetensors")
    assert any(not torch.equal(head[name], released[name]) for name in head), "the head did not train"

    prompt = ClefFlashPrompt(AutoTokenizer.from_pretrained(export))
    questions = parse_questions(QUESTIONS, prompt.limits())
    states = [prompt.render_state(json.loads(record(i)["state"])) for i in range(4)]
    requests = [prompt.encode(questions, state)[:2] for state in states]
    # vLLM runs in its own process, which has not registered the trainer's config classes
    command = ["uv", "run", "python", "-c", VLLM_READ, str(export), json.dumps(requests), f"{tmp_path}/served.json"]
    served = run_process(command, env={"VLLM_NO_USAGE_STATS": "1"}, timeout=600)
    assert served.returncode == 0, f"vLLM failed ({served})"

    config = TrainerModelConfig(name=export.as_posix(), compile=None, ac=None)
    resolve_auto_attn(config)
    model = get_model(config)
    model.to_empty(device="cuda")
    model.init_buffers_post_meta()
    backbone = {name: tensor for name, tensor in model.state_dict().items() if not name.startswith(HEAD)}
    dcp_load(backbone, storage_reader=HuggingFaceStorageReader(path=export.as_posix()), no_dist=True)
    load_joint_head(model, export)
    lengths = [len(ids) for ids, _ in requests]
    input_ids = torch.tensor([[token for ids, _ in requests for token in ids]], device="cuda")
    position_ids = torch.cat([torch.arange(length) for length in lengths])[None].cuda()
    clef = [{"id": str(i), "len": len(ids), "joint_schema": schema} for i, (ids, schema) in enumerate(requests)]
    logits = model(input_ids, position_ids, seq_lens=torch.tensor(lengths, device="cuda"), clef=clef).detach()
    counts = [count for _, schema in requests for count in schema["option_counts"]]
    trained = torch.cat([question.softmax(0) for question in logits.split(counts)]).float().cpu()

    rows = json.loads((tmp_path / "served.json").read_text())
    assert [len(row) for row in rows] == [sum(schema["option_counts"]) for _, schema in requests]
    # Both sides run the head in bf16, after backbones with different kernels
    torch.testing.assert_close(torch.tensor([p for row in rows for p in row]), trained, rtol=0, atol=0.05)
