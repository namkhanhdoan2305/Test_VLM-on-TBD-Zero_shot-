import inspect
import json
from typing import Any

from src.prompts.parser import parse_structured_response
from src.prompts.tier1_perception import TIER1_KEYS, build_tier1_prompt
from src.prompts.tier2_five_minds import (
    TIER2_ALL_KEYS,
    build_tier2_prompt,
    valid_answers_for_item,
)


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str) -> Any:
    if dtype_name == "float16":
        return torch_mod.float16
    if dtype_name == "float32":
        return torch_mod.float32
    raise ValueError(f"Unsupported dtype {dtype_name!r}; expected 'float16' or 'float32'")


_MULTI_GPU_DEVICE_MAPS = {"auto", "balanced", "balanced_low_0", "sequential"}


def _normalize_mapped_device(dev: Any) -> Any | None:
    if dev is None or isinstance(dev, bool):
        return None
    if isinstance(dev, int):
        return f"cuda:{dev}" if dev >= 0 else None
    if isinstance(dev, str):
        cleaned = dev.strip()
        if not cleaned or cleaned.lower() in {"cpu", "disk", "meta"}:
            return None
        if cleaned.isdigit():
            return f"cuda:{cleaned}"
        return cleaned
    dev_type = getattr(dev, "type", None)
    if isinstance(dev_type, str) and dev_type.lower() in {"cpu", "disk", "meta"}:
        return None
    return dev


def _resolve_input_device(model: Any) -> Any:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        for key, dev in device_map.items():
            key_str = str(key)
            if "visual" in key_str or "embed_tokens" in key_str:
                resolved = _normalize_mapped_device(dev)
                if resolved is not None:
                    return resolved
        for dev in device_map.values():
            resolved = _normalize_mapped_device(dev)
            if resolved is not None:
                return resolved
    return getattr(model, "device", None)


def _format_gib(val: float) -> str:
    if val.is_integer():
        return f"{int(val)}GiB"
    return f"{val:g}GiB"


def _build_max_memory(
    torch_mod: Any,
    model_cfg: dict,
    device_map: Any,
) -> dict | None:
    if isinstance(device_map, str) and device_map not in _MULTI_GPU_DEVICE_MAPS:
        return None
    explicit = model_cfg.get("max_memory")
    if isinstance(explicit, dict) and explicit:
        return dict(explicit)
    has_gib_override = (
        model_cfg.get("gpu0_max_memory_gib") is not None
        or model_cfg.get("other_gpu_max_memory_gib") is not None
    )
    if device_map != "balanced_low_0" and not (
        isinstance(device_map, str)
        and device_map in {"auto", "balanced", "sequential"}
        and has_gib_override
    ):
        return None
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return None
    is_available = getattr(cuda, "is_available", None)
    device_count_fn = getattr(cuda, "device_count", None)
    if not callable(is_available) or not callable(device_count_fn):
        return None
    if not is_available():
        return None
    num_gpus = int(device_count_fn())
    if num_gpus <= 1:
        return None
    gpu0_gib = float(model_cfg.get("gpu0_max_memory_gib", 6))
    other_gib = float(model_cfg.get("other_gpu_max_memory_gib", 13))
    get_props = getattr(cuda, "get_device_properties", None)
    max_memory: dict[int, str] = {}
    for idx in range(num_gpus):
        target_gib = gpu0_gib if idx == 0 else other_gib
        if callable(get_props):
            try:
                props = get_props(idx)
                total_bytes = getattr(props, "total_memory", None)
                if isinstance(total_bytes, (int, float)) and total_bytes > 0:
                    total_gib = total_bytes / (1024**3)
                    if total_gib > 0:
                        cap_gib = max(1.0, float(int(total_gib) - 1))
                        target_gib = min(target_gib, cap_gib)
            except Exception:
                pass
        target_gib = max(1.0, target_gib)
        max_memory[idx] = _format_gib(target_gib)
    return max_memory


def _extract_message_image(messages: list[dict]) -> tuple[bool, Any]:
    has_image = False
    first_image: Any = None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image":
                has_image = True
                if first_image is None and block.get("image") is not None:
                    first_image = block.get("image")
    return has_image, first_image


def _build_media_content(
    frames: list,
    text: str,
    target_crop: Any = None,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    if target_crop is not None:
        content.append({"type": "image", "image": target_crop})
    content.append({"type": "video", "video": frames})
    content.append({"type": "text", "text": text})
    return content


class Qwen3VLRunner:
    def __init__(self, model_cfg: dict, backend: Any | None = None) -> None:
        self.model_cfg = model_cfg
        self.backend = backend
        self._hf_model: Any = None
        self._hf_processor: Any = None
        self._process_vision_info: Any = None

    def _load_hf_backend(self) -> tuple[Any, Any, Any]:
        import torch
        import transformers
        from qwen_vl_utils import process_vision_info

        hf_id = self.model_cfg["hf_id"]
        torch_dtype = _resolve_torch_dtype(
            torch,
            str(self.model_cfg.get("dtype", "float16")),
        )
        attn_impl = str(self.model_cfg.get("attn_implementation", "sdpa"))
        if attn_impl == "flash_attention_2":
            raise ValueError(
                "attn_implementation='flash_attention_2' is unsupported on Kaggle T4 (sm_75); use 'sdpa'"
            )
        device_map = self.model_cfg.get("device_map", "auto")

        load_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "attn_implementation": attn_impl,
            "device_map": device_map,
        }
        max_memory = _build_max_memory(torch, self.model_cfg, device_map)
        if max_memory:
            load_kwargs["max_memory"] = max_memory
        if self.model_cfg.get("load_in_4bit"):
            compute_dtype = _resolve_torch_dtype(
                torch,
                str(self.model_cfg.get("bnb_4bit_compute_dtype", "float16")),
            )
            load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=bool(
                    self.model_cfg.get("bnb_4bit_use_double_quant", True)
                ),
                bnb_4bit_quant_type=str(
                    self.model_cfg.get("bnb_4bit_quant_type", "nf4")
                ),
            )

        model_cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
        if model_cls is None:
            model_cls = transformers.AutoModelForImageTextToText

        model = model_cls.from_pretrained(hf_id, **load_kwargs)
        processor = transformers.AutoProcessor.from_pretrained(hf_id)
        self._hf_model = model
        self._hf_processor = processor
        self._process_vision_info = process_vision_info
        return model, processor, process_vision_info

    def _ensure_hf_loaded(self) -> None:
        if (
            self._hf_model is None
            or self._hf_processor is None
            or self._process_vision_info is None
        ):
            self._load_hf_backend()

    def prepare_video_cache(
        self,
        frames: list,
        sample_fps: float = 1.0,
        target_crop: Any = None,
    ) -> Any:
        if not frames:
            raise RuntimeError("No frames extracted for item")
        if self.backend is not None:
            if hasattr(self.backend, "prepare_video_cache"):
                fn = self.backend.prepare_video_cache
                sig = inspect.signature(fn)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                call_kwargs: dict[str, Any] = {}
                if accepts_var_kw or "sample_fps" in sig.parameters:
                    call_kwargs["sample_fps"] = sample_fps
                if accepts_var_kw or "target_crop" in sig.parameters:
                    call_kwargs["target_crop"] = target_crop
                return fn(frames, **call_kwargs)
            return None
        self._ensure_hf_loaded()
        probe_content: list[dict[str, Any]] = []
        if target_crop is not None:
            probe_content.append({"type": "image", "image": target_crop})
        probe_content.extend(
            [
                {"type": "video", "video": frames, "fps": float(sample_fps)},
                {"type": "text", "text": ""},
            ]
        )
        probe_messages = [{"role": "user", "content": probe_content}]
        image_inputs, video_inputs, video_kwargs = self._process_vision_info(
            probe_messages,
            image_patch_size=int(self.model_cfg.get("image_patch_size", 16)),
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        if video_inputs:
            if isinstance(video_inputs[0], tuple) and len(video_inputs[0]) == 2:
                videos_t, metadatas_t = zip(*video_inputs)
                videos = list(videos_t)
                video_metadatas: list[Any] | None = list(metadatas_t)
            else:
                videos = list(video_inputs)
                video_metadatas = None
        else:
            videos = None
            video_metadatas = None
        if video_metadatas is not None and all(m is None for m in video_metadatas):
            video_metadatas = None
        return (image_inputs, videos, video_metadatas, video_kwargs or {})

    def generate_turn(
        self,
        frames: list,
        messages: list[dict],
        max_new_tokens: int,
        video_cache: Any = None,
        sample_fps: float = 1.0,
        target_crop: Any = None,
    ) -> str:
        if self.backend is not None:
            fn = self.backend.generate
            sig = inspect.signature(fn)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            gen_kwargs: dict[str, Any] = {
                "frames": frames,
                "messages": messages,
                "max_new_tokens": max_new_tokens,
                "video_cache": video_cache,
            }
            if accepts_var_kw or "target_crop" in sig.parameters:
                gen_kwargs["target_crop"] = target_crop
            return fn(**gen_kwargs)
        import torch

        self._ensure_hf_loaded()
        has_image_block, msg_image = _extract_message_image(messages)
        effective_crop = target_crop if target_crop is not None else msg_image
        if video_cache is None:
            video_cache = self.prepare_video_cache(
                frames,
                sample_fps=sample_fps,
                target_crop=effective_crop,
            )
        if len(video_cache) == 4:
            images, videos, video_metadatas, video_kwargs = video_cache
        elif len(video_cache) == 3:
            images = None
            videos, video_metadatas, video_kwargs = video_cache
        else:
            raise ValueError(f"Unsupported video_cache length: {len(video_cache)}")
        has_cached_images = images is not None and (
            not hasattr(images, "__len__") or len(images) > 0
        )
        if has_image_block and not has_cached_images and effective_crop is not None:
            image_probe = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": effective_crop},
                        {"type": "text", "text": ""},
                    ],
                }
            ]
            image_inputs, _, _ = self._process_vision_info(
                image_probe,
                image_patch_size=int(self.model_cfg.get("image_patch_size", 16)),
                return_video_kwargs=True,
                return_video_metadata=True,
            )
            images = image_inputs
            has_cached_images = images is not None and (
                not hasattr(images, "__len__") or len(images) > 0
            )
        if video_metadatas is not None and all(m is None for m in video_metadatas):
            video_metadatas = None
        text = self._hf_processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        processor_kwargs: dict[str, Any] = {}
        if video_kwargs:
            processor_kwargs.update(video_kwargs)
        processor_kwargs.update(
            {
                "text": [text],
                "videos": videos,
                "do_sample_frames": False,
                "do_resize": False,
                "padding": True,
                "return_tensors": "pt",
            }
        )
        if has_image_block and has_cached_images:
            processor_kwargs["images"] = images
        else:
            processor_kwargs.pop("images", None)
        if video_metadatas is not None:
            processor_kwargs["video_metadata"] = video_metadatas

        inputs: Any = None
        generated_ids: Any = None
        trimmed_ids: Any = None
        try:
            inputs = self._hf_processor(**processor_kwargs)
            target_device = _resolve_input_device(self._hf_model)
            if target_device is not None and hasattr(inputs, "to"):
                inputs = inputs.to(target_device)
            inference_ctx = getattr(torch, "inference_mode", None)
            ctx = inference_ctx() if callable(inference_ctx) else torch.no_grad()
            with ctx:
                generated_ids = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                )
            prompt_len = inputs["input_ids"].shape[1]
            trimmed_ids = generated_ids[:, prompt_len:]
            decoded = self._hf_processor.batch_decode(
                trimmed_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return decoded[0]
        finally:
            del trimmed_ids
            del generated_ids
            del inputs

    def run_item(
        self,
        frames: list,
        item: dict,
        mode: str,
        completed_tiers: set[str] | None = None,
        tier1_parsed_override: dict | None = None,
        tier1_raw_override: str | None = None,
        tier1_prompt_override: str | None = None,
        sample_fps: float = 1.0,
        target_crop: Any = None,
    ) -> list[dict]:
        if mode not in ("chained", "direct"):
            raise ValueError(f"mode must be 'chained' or 'direct', got {mode!r}")

        done = set(completed_tiers) if completed_tiers is not None else set()
        need_tier1_row = "tier1" not in done
        need_tier2_row = "tier2" not in done
        if not need_tier1_row and not need_tier2_row:
            return []
        if not frames:
            raise RuntimeError(
                f"No frames extracted for item {item.get('item_id', '')}"
            )

        has_target_crop = target_crop is not None
        tier1_valid, tier2_valid = valid_answers_for_item(item)
        video_cache = self.prepare_video_cache(
            frames,
            sample_fps=sample_fps,
            target_crop=target_crop,
        )

        results: list[dict] = []
        t1_parsed: dict | None = tier1_parsed_override
        t1_raw: str | None = tier1_raw_override
        t1_prompt: str | None = tier1_prompt_override

        need_tier1_exec = need_tier1_row or (
            mode == "chained" and need_tier2_row and t1_parsed is None
        )
        if need_tier1_exec:
            t1_prompt = build_tier1_prompt(item, has_target_crop=has_target_crop)
            messages_t1 = [
                {
                    "role": "user",
                    "content": _build_media_content(
                        frames,
                        t1_prompt,
                        target_crop=target_crop,
                    ),
                }
            ]
            max_t1 = int(self.model_cfg.get("max_new_tokens_tier1", 448))
            t1_raw = self.generate_turn(
                frames=frames,
                messages=messages_t1,
                max_new_tokens=max_t1,
                video_cache=video_cache,
                sample_fps=sample_fps,
                target_crop=target_crop,
            )
            res1 = parse_structured_response(t1_raw, TIER1_KEYS, tier1_valid)
            t1_parsed = res1["parsed"]
            if need_tier1_row:
                results.append(
                    {
                        "tier": "tier1",
                        "prompt": t1_prompt,
                        "raw_text": t1_raw,
                        "parsed": res1["parsed"],
                        "parse_ok": res1["parse_ok"],
                        "answers_ok": res1.get("answers_ok", res1["parse_ok"]),
                        "parse_errors": res1["errors"],
                    }
                )

        if need_tier2_row:
            prompt_t2 = build_tier2_prompt(
                item,
                mode=mode,
                tier1_parsed=t1_parsed if mode == "chained" else None,
                has_target_crop=has_target_crop,
            )
            if mode == "chained":
                turn1_prompt = (
                    t1_prompt
                    if t1_prompt is not None
                    else build_tier1_prompt(item, has_target_crop=has_target_crop)
                )
                turn1_reply = (
                    t1_raw
                    if t1_raw is not None
                    else json.dumps(t1_parsed or {}, ensure_ascii=False)
                )
                messages_t2 = [
                    {
                        "role": "user",
                        "content": _build_media_content(
                            frames,
                            turn1_prompt,
                            target_crop=target_crop,
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": turn1_reply},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_t2},
                        ],
                    },
                ]
            else:
                messages_t2 = [
                    {
                        "role": "user",
                        "content": _build_media_content(
                            frames,
                            prompt_t2,
                            target_crop=target_crop,
                        ),
                    }
                ]
            max_t2 = int(self.model_cfg.get("max_new_tokens_tier2", 896))
            t2_raw = self.generate_turn(
                frames=frames,
                messages=messages_t2,
                max_new_tokens=max_t2,
                video_cache=video_cache,
                sample_fps=sample_fps,
                target_crop=target_crop,
            )
            res2 = parse_structured_response(t2_raw, TIER2_ALL_KEYS, tier2_valid)
            results.append(
                {
                    "tier": "tier2",
                    "prompt": prompt_t2,
                    "raw_text": t2_raw,
                    "parsed": res2["parsed"],
                    "parse_ok": res2["parse_ok"],
                    "answers_ok": res2.get("answers_ok", res2["parse_ok"]),
                    "parse_errors": res2["errors"],
                }
            )

        return results
