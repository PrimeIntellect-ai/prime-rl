"""Parity checks for Nemotron-H Omni vision training against vLLM (the rollout engine) and the HF remote code.

Runs on one GPU node, on a few-layer copy of the real checkpoint (the full RADIO tower and projector, the embeddings,
the head and a mamba, a MoE and an attention layer):

    python tools/nemotron_omni_vision_parity.py build  --base <HF snapshot> --out <tiny dir>
    python tools/nemotron_omni_vision_parity.py inputs --tiny <tiny dir> --work <work dir>
    CUDA_VISIBLE_DEVICES=0 python tools/nemotron_omni_vision_parity.py trainer --tiny <tiny> --work <work>
    CUDA_VISIBLE_DEVICES=1 python tools/nemotron_omni_vision_parity.py vllm    --tiny <tiny> --work <work>
    CUDA_VISIBLE_DEVICES=2 python tools/nemotron_omni_vision_parity.py hf      --tiny <tiny> --work <work>
    CUDA_VISIBLE_DEVICES=3,4 torchrun --nproc-per-node 2 tools/nemotron_omni_vision_parity.py cp --tiny <tiny> --work <work>
    python tools/nemotron_omni_vision_parity.py compare --work <work>

Each stage runs in its own process (vLLM, HF remote code and the trainer register different `nemotron_h_omni`
configs) and saves its tensors to the work dir; `compare` prints the parity table.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

IMAGE_TOKEN_ID = 18


# --------------------------------------------------------------------------------------------------------------------
# build: a few-layer copy of the checkpoint
# --------------------------------------------------------------------------------------------------------------------


def build(base: Path, out: Path, layers: list[int]) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    for path in base.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors") and path.name != "model.safetensors.index.json":
            shutil.copy(path, out / path.name)
    config = json.loads((base / "config.json").read_text())
    for key in ("llm_config", "text_config"):
        if key in config and "layers_block_type" in config[key]:
            config[key]["layers_block_type"] = [config[key]["layers_block_type"][i] for i in layers]
            config[key].pop("hybrid_override_pattern", None)
            config[key].pop("num_hidden_layers", None)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    weight_map = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    renames = {
        f"language_model.backbone.layers.{old}.": f"language_model.backbone.layers.{new}."
        for new, old in enumerate(layers)
    }
    wanted: dict[str, str] = {}
    for key in weight_map:
        if key.startswith("language_model.mtp."):
            continue
        if key.startswith("language_model.backbone.layers."):
            prefix = ".".join(key.split(".")[:4]) + "."
            if prefix in renames:
                wanted[key] = renames[prefix] + key[len(prefix) :]
            continue
        wanted[key] = key
    by_file: dict[str, list[str]] = {}
    for key in wanted:
        by_file.setdefault(weight_map[key], []).append(key)
    shard, shard_bytes, shards, index = {}, 0, 0, {}

    def flush():
        nonlocal shard, shard_bytes, shards
        if shard:
            name = f"model-{shards:05d}.safetensors"
            save_file(shard, out / name, metadata={"format": "pt"})
            index.update({key: name for key in shard})
            shards += 1
            shard, shard_bytes = {}, 0

    for file, keys in sorted(by_file.items()):
        with safe_open(base / file, framework="pt") as f:
            for key in keys:
                tensor = f.get_tensor(key)
                shard[wanted[key]] = tensor
                shard_bytes += tensor.numel() * tensor.element_size()
                if shard_bytes > 4 * 1024**3:
                    flush()
    flush()
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=2))
    print(f"wrote {len(index)} tensors in {shards} shards to {out}; layers {layers}")


# --------------------------------------------------------------------------------------------------------------------
# inputs: images (as data URLs) and prompts
# --------------------------------------------------------------------------------------------------------------------


def _synthetic(width: int, height: int, seed: int, mode: str = "RGB"):
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.stack(
        [
            (xx * 255 / max(width - 1, 1)),
            (yy * 255 / max(height - 1, 1)),
            ((xx + yy) * 127 / max(width + height - 2, 1) + 64),
        ],
        axis=-1,
    )
    noise = rng.normal(0, 18, size=base.shape)
    array = np.clip(base + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(array, "RGB")
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        x0, y0 = int(rng.integers(0, width)), int(rng.integers(0, height))
        x1, y1 = x0 + int(rng.integers(1, max(2, width // 3))), y0 + int(rng.integers(1, max(2, height // 3)))
        draw.rectangle([x0, y0, x1, y1], fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        draw.text((x0, y0), "prime 1234", fill=(0, 0, 0))
    if mode == "RGBA":
        image = image.convert("RGBA")
        alpha = np.full((height, width), 255, dtype=np.uint8)
        alpha[: height // 2, : width // 2] = 0
        alpha[height // 2 :, width // 2 :] = 128
        image.putalpha(Image.fromarray(alpha, "L"))
    elif mode == "L":
        image = image.convert("L")
    elif mode == "P":
        image = image.convert("P", palette=Image.Palette.ADAPTIVE, colors=64)
        image.info["transparency"] = 0
    return image


def _data_url(image, fmt: str, exif: bytes | None = None) -> str:
    buffer = io.BytesIO()
    kwargs = {"exif": exif} if exif is not None else {}
    if fmt == "JPEG":
        kwargs["quality"] = 90
    image.save(buffer, format=fmt, **kwargs)
    mime = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp"}[fmt]
    return f"data:image/{mime};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def test_images() -> dict[str, str]:
    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees on display
    return {
        "screenshot_1280x800": _data_url(_synthetic(1280, 800, 1), "PNG"),
        "photo_4000x3000": _data_url(_synthetic(4000, 3000, 2), "JPEG"),
        "tall_200x3000": _data_url(_synthetic(200, 3000, 3), "PNG"),
        "icon_rgba_24x24": _data_url(_synthetic(24, 24, 4, "RGBA"), "PNG"),
        "rgba_640x480": _data_url(_synthetic(640, 480, 5, "RGBA"), "PNG"),
        "exif_rotated_640x480": _data_url(_synthetic(640, 480, 6), "JPEG", exif=exif.tobytes()),
        "gray_300x500": _data_url(_synthetic(300, 500, 7, "L"), "PNG"),
        "palette_tRNS_333x222": _data_url(_synthetic(333, 222, 8, "P"), "PNG"),
        "fullhd_1920x1080": _data_url(_synthetic(1920, 1080, 9), "WEBP"),
        "odd_1001x77": _data_url(_synthetic(1001, 77, 10), "PNG"),
    }


def make_inputs(tiny: Path, work: Path) -> None:
    from transformers import AutoTokenizer

    work.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(tiny)
    images = test_images()
    names = list(images)

    def ids(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False).input_ids

    samples = [
        # text, image, text, image, text
        {
            "segments": [
                "User: compare these two screenshots.\n",
                names[0],
                "\nand\n",
                names[5],
                "\nAssistant: The first one shows a gradient.",
            ],
        },
        {"segments": ["Describe the photo: ", names[1], " It is a large photo with rectangles and some text."]},
        {"segments": ["A short text-only sample about images and tokens, used as the language model control."]},
        {"segments": [names[2], names[3], "Two images back to back, then text.", names[4]]},
        {
            "segments": [
                "Grayscale: ",
                names[6],
                " palette: ",
                names[7],
                " wide: ",
                names[8],
                " thin: ",
                names[9],
                " done.",
            ]
        },
    ]
    for sample in samples:
        prompt, sample_images = [], []
        for segment in sample["segments"]:
            if segment in images:
                prompt.append(IMAGE_TOKEN_ID)
                sample_images.append(segment)
            else:
                prompt.extend(ids(segment))
        sample["prompt_ids"] = prompt
        sample["images"] = sample_images
    (work / "inputs.json").write_text(json.dumps({"images": images, "samples": samples}))
    print(
        f"wrote {len(samples)} samples with {sum(len(s['images']) for s in samples)} images to {work / 'inputs.json'}"
    )


def _load_inputs(work: Path) -> dict:
    return json.loads((work / "inputs.json").read_text())


def _image_runs(ids: list[int]) -> list[tuple[int, int]]:
    runs, start = [], None
    for index, token in enumerate([*ids, -1]):
        if token == IMAGE_TOKEN_ID and start is None:
            start = index
        elif token != IMAGE_TOKEN_ID and start is not None:
            runs.append((start, index - start))
            start = None
    return runs


# --------------------------------------------------------------------------------------------------------------------
# vllm: placeholder expansion, preprocessing, image embeddings, prompt logprobs, and a dummy boot + broadcast reload
# --------------------------------------------------------------------------------------------------------------------


def run_vllm(tiny: Path, work: Path, max_model_len: int) -> None:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import LLM, SamplingParams
    from vllm.multimodal.media.image import ImageMediaIO
    from vllm.transformers_utils.processors.nano_nemotron_vl import DynamicResolutionImageTiler

    inputs = _load_inputs(work)
    media_io = ImageMediaIO(image_mode="RGB")

    def decode(url: str):
        header, payload = url.split(",", 1)
        return media_io.load_base64(header.split(";")[0].removeprefix("data:"), payload).media

    decoded = {name: decode(url) for name, url in inputs["images"].items()}
    config = json.loads((tiny / "config.json").read_text())
    args = config["vision_config"]["args"]
    tiler = DynamicResolutionImageTiler(
        max_model_len=max_model_len,
        patch_size=config["patch_size"],
        min_num_patches=args["min_num_patches"],
        max_num_patches=args["max_num_patches"],
        downsample_ratio=config["downsample_ratio"],
        norm_mean=config["norm_mean"],
        norm_std=config["norm_std"],
        do_cpu_normalize=False,
    )
    preprocessed = {}
    for name, image in decoded.items():
        # One image per processor call, as the multimodal processor cache processes the items it has not seen.
        pixel_values, num_tokens = tiler._images_to_pixel_values_lst(text_prompt_length=0, images=[image])
        preprocessed[name] = {
            "chw": pixel_values[0].contiguous(),
            "num_tokens": num_tokens[0],
            "decoded": torch.from_numpy(np.asarray(image).copy()),
        }
    torch.save(preprocessed, work / "vllm_preprocessed.pt")

    common = dict(
        model=str(tiny),
        max_model_len=max_model_len,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.45,
        limit_mm_per_prompt={"image": 8},
        max_num_seqs=8,
    )
    params = SamplingParams(max_tokens=1, temperature=1.0, prompt_logprobs=0)
    prompts = [
        {"prompt_token_ids": s["prompt_ids"], "multi_modal_data": {"image": [decoded[n] for n in s["images"]]}}
        if s["images"]
        else {"prompt_token_ids": s["prompt_ids"]}
        for s in inputs["samples"]
    ]

    def run(llm) -> list[dict]:
        results = []
        for output in llm.generate(prompts, params, use_tqdm=False):
            logprobs = [float("nan")]
            for token, entry in zip(output.prompt_token_ids[1:], output.prompt_logprobs[1:]):
                logprobs.append(entry[token].logprob)
            results.append({"prompt_token_ids": list(output.prompt_token_ids), "logprobs": logprobs})
        return results

    llm = LLM(**common)
    vllm_results = run(llm)

    def embed(model):
        outputs = {}
        with torch.inference_mode():
            for name, item in preprocessed.items():
                chw = item["chw"].to("cuda")
                embeds = model.embed_multimodal(
                    pixel_values_flat=[chw],
                    imgs_sizes=[(chw.shape[-2], chw.shape[-1])],
                    num_tokens_per_image=[item["num_tokens"]],
                )
                outputs[name] = embeds[0].float().cpu()
        return outputs

    vllm_embeds = llm.apply_model(embed)[0]
    torch.save({"results": vllm_results, "embeds": vllm_embeds}, work / "vllm.pt")
    del llm
    import gc

    gc.collect()
    torch.cuda.empty_cache()

    # Dummy boot + reload with the trainer's prime -> HF conversion (what the startup weight broadcast does).
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from prime_rl.inference.vllm.worker.weight_transfer import load_weights_checkpoint_layerwise

    registered = dict(CONFIG_MAPPING._extra_content)
    from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime
    from prime_rl.trainer.models.nemotron_h import NemotronHForCausalLM
    from prime_rl.trainer.models.nemotron_h.configuration_nemotron_h import NemotronHOmniConfig
    from prime_rl.utils.weights import load_state_dict

    # Importing the trainer models registers prime's configs (`nemotron_h`, `nemotron_h_omni`, ...) with transformers;
    # vLLM needs the native ones, as in the inference server, which never imports the trainer models.
    CONFIG_MAPPING._extra_content.clear()
    CONFIG_MAPPING._extra_content.update(registered)

    prime_config = NemotronHOmniConfig.from_pretrained(tiny)
    prime_config.language_model_only = False
    with torch.device("meta"):
        prime_model = NemotronHForCausalLM(prime_config)
    state = load_state_dict(tiny)
    state = apply_hf_to_prime(state, prime_model.conversion_chain(prime_model.config))
    for key in prime_model.state_dict():
        if key.endswith((".ls1", ".ls2")):
            state[key] = torch.ones(prime_model.state_dict()[key].shape, dtype=torch.bfloat16)
    assert state.keys() == prime_model.state_dict().keys(), set(state) ^ set(prime_model.state_dict())
    hf_state = prime_model.convert_to_hf(state)
    layer_prefix = "language_model.backbone.layers."

    def order(key: str) -> tuple[int, str]:
        return (int(key[len(layer_prefix) :].split(".")[0]) if key.startswith(layer_prefix) else -1, key)

    ordered = [(key, hf_state[key]) for key in sorted(hf_state, key=order)]

    dummy = LLM(**common, load_format="dummy")
    vllm_config = dummy.llm_engine.vllm_config

    def reload(model):
        weights = ((key, value.to("cuda")) for key, value in ordered)
        load_weights_checkpoint_layerwise(model, weights, vllm_config.model_config, vllm_config)
        return True

    dummy.apply_model(reload)
    reloaded = run(dummy)
    reloaded_embeds = dummy.apply_model(embed)[0]
    torch.save({"results": reloaded, "embeds": reloaded_embeds}, work / "vllm_reloaded.pt")
    print("vllm stage done")


# --------------------------------------------------------------------------------------------------------------------
# trainer: materialize + packed forward with images
# --------------------------------------------------------------------------------------------------------------------


def _trainer_model(tiny: Path, attn: str):
    from transformers import AutoConfig

    import prime_rl.trainer.models  # noqa: F401  (registers the PrimeRL configs)
    from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime
    from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
    from prime_rl.trainer.models.nemotron_h import NemotronHForCausalLM
    from prime_rl.utils.utils import default_dtype
    from prime_rl.utils.weights import load_state_dict

    config = AutoConfig.from_pretrained(tiny, attn_implementation=attn)
    config.language_model_only = False
    config.text_config._attn_implementation = attn
    with torch.device("cuda"), default_dtype(torch.bfloat16):
        model = NemotronHForCausalLM(config)
    state = apply_hf_to_prime(load_state_dict(tiny), model.conversion_chain(model.config))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.endswith((".ls1", ".ls2"))]
    assert not missing and not unexpected, (missing, unexpected)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith((".ls1", ".ls2")):
                param.fill_(1.0)
    model.init_buffers_post_meta()
    inject_prime_lm_head(model)
    model.eval()
    return model


def _packed_batch(inputs: dict, vllm_results: list[dict], pad_to: int = 1):
    from prime_rl.transports.batch import MMImageRef, MMRefs

    ids, seq_lens, refs, offset = [], [], [], 0
    for sample, result in zip(inputs["samples"], vllm_results):
        expanded = result["prompt_token_ids"]
        runs = _image_runs(expanded)
        assert len(runs) == len(sample["images"]), (len(runs), sample["images"])
        for name, (start, length) in zip(sample["images"], runs):
            refs.append(MMImageRef(url=inputs["images"][name], offset=offset + start, length=length))
        ids.extend(expanded)
        seq_lens.append(len(expanded))
        offset += len(expanded)
    padding = -len(ids) % pad_to
    if padding:
        ids.extend([0] * padding)
        seq_lens.append(padding)
    return torch.tensor(ids).unsqueeze(0), torch.tensor(seq_lens), MMRefs(images=refs)


def _logprobs(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Per-position logprob of each token given the prefix (position 0 is nan), in fp32, chunked."""
    out = torch.full((ids.shape[-1],), float("nan"))
    for start in range(0, ids.shape[-1] - 1, 4096):
        stop = min(start + 4096, ids.shape[-1] - 1)
        chunk = torch.log_softmax(logits[0, start:stop].float(), dim=-1)
        out[start + 1 : stop + 1] = chunk.gather(-1, ids[0, start + 1 : stop + 1].to(chunk.device)[:, None])[:, 0].cpu()
    return out


def run_trainer(tiny: Path, work: Path, attn: str) -> None:
    from prime_rl.trainer.models.nemotron_h.vision import RadioSpec, materialize_nemotron_omni_images

    inputs = _load_inputs(work)
    vllm_results = torch.load(work / "vllm.pt")["results"]
    model = _trainer_model(tiny, attn)
    spec = RadioSpec(model.config)

    input_ids, seq_lens, refs = _packed_batch(inputs, vllm_results)
    mm_kwargs = materialize_nemotron_omni_images(refs, spec)
    # The trainer's uint8 patches, per image, for the pixel comparison with vLLM's tiler.
    per_image, start = {}, 0
    names = [name for sample in inputs["samples"] for name in sample["images"]]
    for name, (rows, cols) in zip(names, mm_kwargs["image_grid_hw"].tolist()):
        per_image[name] = {"patches": mm_kwargs["pixel_values"][start : start + rows * cols], "grid": (rows, cols)}
        start += rows * cols
    with torch.no_grad():
        embeds = {}
        for name, item in per_image.items():
            embeds[name] = model.model.visual(item["patches"].cuda(), [item["grid"]]).float().cpu()
        logits = model(
            input_ids.cuda(),
            seq_lens=seq_lens.cuda(),
            **{key: value.cuda() for key, value in mm_kwargs.items()},
        )["logits"]
    logprobs = _logprobs(logits, input_ids)
    torch.save(
        {"per_image": per_image, "embeds": embeds, "logprobs": logprobs, "seq_lens": seq_lens, "input_ids": input_ids},
        work / "trainer.pt",
    )
    print("trainer stage done")


# --------------------------------------------------------------------------------------------------------------------
# cp: the trainer's packed multimodal forward with context parallelism (cp=2) against cp=1
# --------------------------------------------------------------------------------------------------------------------


def run_cp(tiny: Path, work: Path, attn: str) -> None:
    import torch.distributed as dist

    from prime_rl.trainer.models.layers.ulysses_attn import substitute_ulysses_attn
    from prime_rl.trainer.models.nemotron_h.vision import RadioSpec, materialize_nemotron_omni_images
    from prime_rl.utils.cp import CPContext

    dist.init_process_group("nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    inputs = _load_inputs(work)
    vllm_results = torch.load(work / "vllm.pt")["results"]
    model = _trainer_model(tiny, attn)
    input_ids, seq_lens, refs = _packed_batch(inputs, vllm_results, pad_to=world_size)
    mm_kwargs = {k: v.cuda() for k, v in materialize_nemotron_omni_images(refs, RadioSpec(model.config)).items()}
    with torch.no_grad():
        reference = model(input_ids.cuda(), seq_lens=seq_lens.cuda(), **mm_kwargs)["logits"]

    group = dist.new_group(list(range(world_size)))
    substitute_ulysses_attn(group, attn_impl=attn)
    context = CPContext(group, rank, world_size)
    for module in model.modules():
        if hasattr(module, "cp_context"):
            module.cp_context = context
    with torch.no_grad():
        # Unsharded ids and image kwargs in (as the RL loop passes a multimodal micro batch); this rank's shard out.
        sharded = model(input_ids.cuda(), seq_lens=seq_lens.cuda(), seq_lens_are_pre_shard=True, **mm_kwargs)["logits"]
    shard = reference.chunk(world_size, dim=1)[rank]
    diff = (sharded.float() - shard.float()).abs()
    gathered = [torch.zeros(2, device="cuda") for _ in range(world_size)]
    dist.all_gather(gathered, torch.stack([diff.max(), diff.mean()]))
    if rank == 0:
        stats = torch.stack(gathered).cpu()
        torch.save({"max_abs": stats[:, 0].max().item(), "mean_abs": stats[:, 1].mean().item()}, work / "cp.pt")
        print(f"cp={world_size} vs cp=1 logits: max abs {stats[:, 0].max():.4g}, mean abs {stats[:, 1].mean():.4g}")
    dist.destroy_process_group()


# --------------------------------------------------------------------------------------------------------------------
# hf: the checkpoint's remote code (vision embeddings and per-sample logprobs)
# --------------------------------------------------------------------------------------------------------------------


def run_hf(tiny: Path, work: Path) -> None:
    from transformers import AutoModel

    inputs = _load_inputs(work)
    trainer = torch.load(work / "trainer.pt")
    vllm_results = torch.load(work / "vllm.pt")["results"]
    model = AutoModel.from_pretrained(tiny, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    config = json.loads((tiny / "config.json").read_text())
    mean = torch.tensor(config["norm_mean"], dtype=torch.float32)
    std = torch.tensor(config["norm_std"], dtype=torch.float32)
    scale, shift = ((1.0 / 255.0) / std).cuda(), (-mean / std).cuda()

    def image_tensor(item) -> torch.Tensor:
        rows, cols = item["grid"]
        patches = item["patches"].cuda().reshape(rows, cols, 3, 16, 16).permute(2, 0, 3, 1, 4)
        chw = patches.reshape(3, rows * 16, cols * 16).float()
        return (chw * scale[:, None, None] + shift[:, None, None]).to(torch.bfloat16)[None]

    embeds, logprobs = {}, []
    with torch.no_grad():
        for name, item in trainer["per_image"].items():
            embeds[name] = model.vision_projector(image_tensor(item), model.vision_model).float().cpu()
        for sample, result in zip(inputs["samples"], vllm_results):
            ids = torch.tensor(result["prompt_token_ids"]).unsqueeze(0).cuda()
            # The remote code's merge (masked_scatter of the image embeddings in order); its list path concatenates
            # per-image outputs along the batch dim, which only works for images of one size.
            inputs_embeds = model.get_input_embeddings()(ids)
            if sample["images"]:
                image_embeds = torch.cat([embeds[name].flatten(0, -2) for name in sample["images"]])
                mask = (ids == IMAGE_TOKEN_ID).unsqueeze(-1).expand_as(inputs_embeds)
                inputs_embeds = inputs_embeds.masked_scatter(mask, image_embeds.cuda().to(inputs_embeds.dtype))
            logits = model(inputs_embeds=inputs_embeds).logits
            logprobs.append(_logprobs(logits, ids))
    torch.save({"embeds": embeds, "logprobs": logprobs}, work / "hf.pt")
    print("hf stage done")


# --------------------------------------------------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------------------------------------------------


def _diff(a: torch.Tensor, b: torch.Tensor) -> str:
    a, b = a.float(), b.float()
    abs_diff = (a - b).abs()
    rel = abs_diff.norm() / b.norm().clamp_min(1e-12)
    return f"max abs {abs_diff.max():.3g}  mean abs {abs_diff.mean():.3g}  rel L2 {rel:.3g}  (|ref| max {b.abs().max():.3g})"


def compare(work: Path) -> None:
    inputs = _load_inputs(work)
    pre = torch.load(work / "vllm_preprocessed.pt")
    trainer = torch.load(work / "trainer.pt")
    vllm = torch.load(work / "vllm.pt")
    report = {}

    print("== preprocessing: trainer materialize vs vLLM (ImageMediaIO + DynamicResolutionImageTiler) ==")
    names = list(inputs["images"])
    counts_ok = True
    for name in names:
        item = trainer["per_image"][name]
        rows, cols = item["grid"]
        chw = pre[name]["chw"]
        vllm_patches = chw.reshape(3, rows, 16, cols, 16).permute(1, 3, 0, 2, 4).reshape(rows * cols, -1)
        equal = chw.shape[-2:] == (rows * 16, cols * 16) and torch.equal(vllm_patches, item["patches"])
        mismatched = int((vllm_patches != item["patches"]).sum()) if chw.shape[-2:] == (rows * 16, cols * 16) else -1
        tokens = rows * cols // 4
        counts_ok &= tokens == pre[name]["num_tokens"]
        print(
            f"  {name:24s} grid {rows}x{cols}  tokens trainer {tokens} vLLM {pre[name]['num_tokens']}  "
            f"pixels {'identical' if equal else f'{mismatched} uint8 values differ'}"
        )
        report.setdefault("pixels_identical", []).append(bool(equal))

    print("== placeholder counts: trainer vs vLLM generate (expanded prompt) ==")
    for sample, result in zip(inputs["samples"], vllm["results"]):
        runs = [length for _, length in _image_runs(result["prompt_token_ids"])]
        expected = [
            trainer["per_image"][name]["grid"][0] * trainer["per_image"][name]["grid"][1] // 4
            for name in sample["images"]
        ]
        counts_ok &= runs == expected
        print(
            f"  images {sample['images']}: vLLM runs {runs} trainer {expected} {'OK' if runs == expected else 'MISMATCH'}"
        )
    report["token_counts_match"] = counts_ok

    print("== image embeddings (bf16 forward, compared in fp32) ==")
    hf = torch.load(work / "hf.pt") if (work / "hf.pt").exists() else None
    reloaded = torch.load(work / "vllm_reloaded.pt") if (work / "vllm_reloaded.pt").exists() else None
    for name in names:
        print(f"  {name}")
        print(f"    trainer vs vLLM : {_diff(trainer['embeds'][name], vllm['embeds'][name])}")
        if hf is not None:
            print(f"    trainer vs HF   : {_diff(trainer['embeds'][name], hf['embeds'][name])}")
            print(f"    HF vs vLLM      : {_diff(hf['embeds'][name], vllm['embeds'][name])}")
        if reloaded is not None:
            print(f"    vLLM reloaded vs vLLM disk: {_diff(reloaded['embeds'][name], vllm['embeds'][name])}")

    print("== logprobs (trainer packed forward vs per-sample vLLM / HF) ==")
    offsets = np.cumsum([0] + [len(r["prompt_token_ids"]) for r in vllm["results"]])
    for index, (sample, result) in enumerate(zip(inputs["samples"], vllm["results"])):
        start, stop = offsets[index], offsets[index + 1]
        ids = torch.tensor(result["prompt_token_ids"])
        mine = trainer["logprobs"][start:stop]
        mine[0] = float("nan")  # the packed row's first token of a sample has no prefix in its sample
        ref = torch.tensor(result["logprobs"])
        text = ids != IMAGE_TOKEN_ID
        text[0] = False
        after = torch.zeros_like(text)
        runs = _image_runs(result["prompt_token_ids"])
        if runs:
            after[runs[0][0] :] = True
        after &= text
        line = f"  sample {index} ({len(sample['images'])} images, {len(ids)} tokens): "
        d = (mine[text] - ref[text]).abs()
        line += f"vLLM: text tokens mean abs {d.mean():.4f} max {d.max():.4f}"
        if after.any():
            d_after = (mine[after] - ref[after]).abs()
            line += f"; after first image mean {d_after.mean():.4f} max {d_after.max():.4f}"
        if hf is not None:
            d_hf = (mine[text] - hf["logprobs"][index][text]).abs()
            d_hv = (hf["logprobs"][index][text] - ref[text]).abs()
            line += f" | HF: mean {d_hf.mean():.4f} max {d_hf.max():.4f} | HF vs vLLM mean {d_hv.mean():.4f}"
        if reloaded is not None:
            rl = torch.tensor(reloaded["results"][index]["logprobs"])
            d_rl = (rl[text] - ref[text]).abs()
            line += f" | vLLM reloaded vs disk max {d_rl.max():.3g}"
        print(line)
    if (work / "cp.pt").exists():
        cp = torch.load(work / "cp.pt")
        print(f"== cp=2 vs cp=1 trainer logits: max abs {cp['max_abs']:.4g} mean abs {cp['mean_abs']:.4g} ==")
    print(json.dumps(report))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build", "inputs", "vllm", "trainer", "hf", "cp", "compare"])
    parser.add_argument("--base", type=Path)
    parser.add_argument("--tiny", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--layers", default="0,1,7")
    parser.add_argument("--attn", default="flash_attention_3")
    parser.add_argument("--max-model-len", type=int, default=262144)
    args = parser.parse_args()
    if args.stage == "build":
        build(args.base, args.out, [int(i) for i in args.layers.split(",")])
    elif args.stage == "inputs":
        make_inputs(args.tiny, args.work)
    elif args.stage == "vllm":
        run_vllm(args.tiny, args.work, args.max_model_len)
    elif args.stage == "trainer":
        run_trainer(args.tiny, args.work, args.attn)
    elif args.stage == "hf":
        run_hf(args.tiny, args.work)
    elif args.stage == "cp":
        run_cp(args.tiny, args.work, args.attn)
    else:
        compare(args.work)


if __name__ == "__main__":
    main()
