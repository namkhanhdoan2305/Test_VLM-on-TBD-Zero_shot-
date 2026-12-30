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

    def prepare_video_cache(self, frames: list, sample_fps: float = 1.0) -> Any:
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
                if accepts_var_kw or "sample_fps" in sig.parameters:
                    return fn(frames, sample_fps=sample_fps)
                return fn(frames)
            return None
        self._ensure_hf_loaded()
        probe_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": frames, "fps": float(sample_fps)},
                    {"type": "text", "text": ""},
                ],
            }
        ]
        _, video_inputs, video_kwargs = self._process_vision_info(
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
        return (videos, video_metadatas, video_kwargs or {})

    def generate_turn(
        self,
        frames: list,
        messages: list[dict],
        max_new_tokens: int,
        video_cache: Any = None,
        sample_fps: float = 1.0,
    ) -> str:
        if self.backend is not None:
            return self.backend.generate(
                frames=frames,
                messages=messages,
                max_new_tokens=max_new_tokens,
                video_cache=video_cache,
            )
        import torch

        self._ensure_hf_loaded()
        if video_cache is None:
            video_cache = self.prepare_video_cache(frames, sample_fps=sample_fps)
        videos, video_metadatas, video_kwargs = video_cache
        if video_metadatas is not None and all(m is None for m in video_metadatas):
            video_metadatas = None
        text = self._hf_processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        processor_kwargs: dict[str, Any] = {
            "text": [text],
            "videos": videos,
            "do_sample_frames": False,
            "do_resize": False,
            "padding": True,
            "return_tensors": "pt",
        }
        if video_metadatas is not None:
            processor_kwargs["video_metadata"] = video_metadatas
        if video_kwargs:
            processor_kwargs.update(video_kwargs)
        inputs = self._hf_processor(**processor_kwargs)
        target_device = getattr(self._hf_model, "device", None)
        if target_device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(target_device)
        with torch.no_grad():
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

        tier1_valid, tier2_valid = valid_answers_for_item(item)
        video_cache = self.prepare_video_cache(frames, sample_fps=sample_fps)

        results: list[dict] = []
        t1_parsed: dict | None = tier1_parsed_override
        t1_raw: str | None = tier1_raw_override
        t1_prompt: str | None = tier1_prompt_override

        need_tier1_exec = need_tier1_row or (
            mode == "chained" and need_tier2_row and t1_parsed is None
        )
        if need_tier1_exec:
            t1_prompt = build_tier1_prompt(item)
            messages_t1 = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": frames},
                        {"type": "text", "text": t1_prompt},
                    ],
                }
            ]
            max_t1 = int(self.model_cfg.get("max_new_tokens_tier1", 320))
            t1_raw = self.generate_turn(
                frames=frames,
                messages=messages_t1,
                max_new_tokens=max_t1,
                video_cache=video_cache,
                sample_fps=sample_fps,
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
                        "parse_errors": res1["errors"],
                    }
                )

        if need_tier2_row:
            prompt_t2 = build_tier2_prompt(
                item,
                mode=mode,
                tier1_parsed=t1_parsed if mode == "chained" else None,
            )
            if mode == "chained":
                turn1_prompt = (
                    t1_prompt if t1_prompt is not None else build_tier1_prompt(item)
                )
                turn1_reply = (
                    t1_raw
                    if t1_raw is not None
                    else json.dumps(t1_parsed or {}, ensure_ascii=False)
                )
                messages_t2 = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": frames},
                            {"type": "text", "text": turn1_prompt},
                        ],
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
                        "content": [
                            {"type": "video", "video": frames},
                            {"type": "text", "text": prompt_t2},
                        ],
                    }
                ]
            max_t2 = int(self.model_cfg.get("max_new_tokens_tier2", 512))
            t2_raw = self.generate_turn(
                frames=frames,
                messages=messages_t2,
                max_new_tokens=max_t2,
                video_cache=video_cache,
                sample_fps=sample_fps,
            )
            res2 = parse_structured_response(t2_raw, TIER2_ALL_KEYS, tier2_valid)
            results.append(
                {
                    "tier": "tier2",
                    "prompt": prompt_t2,
                    "raw_text": t2_raw,
                    "parsed": res2["parsed"],
                    "parse_ok": res2["parse_ok"],
                    "parse_errors": res2["errors"],
                }
            )

        return results
