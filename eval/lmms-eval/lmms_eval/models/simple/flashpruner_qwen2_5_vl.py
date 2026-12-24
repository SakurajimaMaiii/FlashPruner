from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.simple.qwen2_5_vl import (
    Qwen2_5_VL,
    _build_video_content,
    _interleave_visual_content,
    _process_vision_inputs,
    _strip_visual_placeholders,
)


_QWEN25_VL_7B_HIDDEN_SIZE = 3584
_QWEN25_VL_7B_NUM_LAYERS = 28
_SUPPORTED_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _find_flashpruner_source() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "infer" / "src"
        model_file = candidate / "flashpruner" / "modeling_qwen2_5_vl.py"
        if model_file.is_file():
            return candidate
    raise ImportError(
        "Cannot locate FlashPruner's infer/src/flashpruner package. "
        "Run this adapter from a FlashPruner checkout or add infer/src to PYTHONPATH."
    )


def _load_flashpruner_model_class():
    try:
        from flashpruner import FlashPrunerQwen2_5_VLForConditionalGeneration
    except ImportError:
        source = str(_find_flashpruner_source())
        if source not in sys.path:
            sys.path.insert(0, source)
        from flashpruner import FlashPrunerQwen2_5_VLForConditionalGeneration
    return FlashPrunerQwen2_5_VLForConditionalGeneration


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@register_model("flashpruner_qwen2_5_vl")
class FlashPrunerQwen2_5_VL(Qwen2_5_VL):
    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        pruner_checkpoint: Optional[str] = None,
        retention_ratio: float = 0.10,
        gamma: int = 6,
        early_exit_layers: Optional[int] = 7,
        device: Optional[str] = "cuda",
        device_map: Optional[str] = None,
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: Optional[str] = None,
        dtype: str = "bfloat16",
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1605632,
        image_min_pixels: Optional[int] = None,
        image_max_pixels: Optional[int] = None,
        video_min_pixels: Optional[int] = None,
        video_max_pixels: Optional[int] = None,
        max_num_frames: int = 32,
        fps: Optional[float] = None,
        video_nframes: Optional[int] = None,
        system_prompt: Optional[str] = "You are a helpful assistant.",
        interleave_visuals: Optional[bool] = False,
        reasoning_prompt: Optional[str] = None,
        **kwargs,
    ) -> None:
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected FlashPruner model arguments: {unexpected}")
        if not pruner_checkpoint:
            raise ValueError(
                "pruner_checkpoint is required, for example "
                "pruner_checkpoint=/path/to/pruner.pt"
            )
        if int(batch_size) != 1:
            raise ValueError(
                "FlashPruner lmms-eval integration currently requires batch_size=1 "
                "per process."
            )
        if not 0.0 < float(retention_ratio) <= 1.0:
            raise ValueError("retention_ratio must be in the interval (0, 1]")
        if int(gamma) < 0:
            raise ValueError("gamma must be non-negative")
        if dtype not in _SUPPORTED_DTYPES:
            supported = ", ".join(sorted(_SUPPORTED_DTYPES))
            raise ValueError(f"dtype must be one of: {supported}")
        valid_attention = (None, "flash_attention_2", "sdpa", "eager")
        if attn_implementation not in valid_attention:
            raise ValueError(
                f"attn_implementation must be one of {valid_attention}, "
                f"got {attn_implementation}"
            )

        lmms.__init__(self)

        checkpoint = Path(pruner_checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"FlashPruner checkpoint not found: {checkpoint}")
        self._pruner_checkpoint = checkpoint
        self.retention_ratio = float(retention_ratio)
        self.gamma = int(gamma)
        self._dtype_name = dtype
        self.use_cache = use_cache
        self.last_generation_metrics = None

        accelerator = Accelerator()
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            if accelerator.distributed_type != DistributedType.MULTI_GPU:
                raise ValueError(
                    "FlashPruner currently supports single-GPU, CPU, or torchrun "
                    "MULTI_GPU evaluation; FSDP is not supported."
                )
            self._device = torch.device(
                f"cuda:{accelerator.local_process_index}"
            )
        else:
            self._device = torch.device(device or "cuda")
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "FlashPruner was asked to use CUDA, but CUDA is not available. "
                "Pass device=cpu or device=cuda:N explicitly."
            )
        self.device_map = str(self._device)

        model_class = _load_flashpruner_model_class()
        model_kwargs = {"dtype": _SUPPORTED_DTYPES[dtype]}
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation
        self._model = model_class.from_pretrained(pretrained, **model_kwargs)

        text_config = getattr(self._model.config, "text_config", None)
        hidden_size = getattr(text_config, "hidden_size", None)
        num_layers = getattr(text_config, "num_hidden_layers", None)
        if (
            getattr(self._model.config, "model_type", None) != "qwen2_5_vl"
            or hidden_size != _QWEN25_VL_7B_HIDDEN_SIZE
            or num_layers != _QWEN25_VL_7B_NUM_LAYERS
        ):
            del self._model
            raise ValueError(
                "flashpruner_qwen2_5_vl only supports Qwen/Qwen2.5-VL-7B-Instruct "
                f"(model_type=qwen2_5_vl, hidden_size={_QWEN25_VL_7B_HIDDEN_SIZE}, "
                f"num_hidden_layers={_QWEN25_VL_7B_NUM_LAYERS}); got "
                f"model_type={getattr(text_config, 'model_type', None)}, "
                f"hidden_size={hidden_size}, num_hidden_layers={num_layers}"
            )

        if early_exit_layers is not None:
            early_exit_layers = int(early_exit_layers)
            if not 0 < early_exit_layers < num_layers:
                raise ValueError(
                    "early_exit_layers must be None or between 1 and "
                    f"{num_layers - 1}, got {early_exit_layers}"
                )
        self.early_exit_layers = early_exit_layers

        self._model.load_flashpruner_checkpoint(str(checkpoint))
        self._model.to(self._device)
        self._model.eval()

        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.image_min_pixels = (
            image_min_pixels if image_min_pixels is not None else min_pixels
        )
        self.image_max_pixels = (
            image_max_pixels if image_max_pixels is not None else max_pixels
        )
        self.video_min_pixels = (
            video_min_pixels if video_min_pixels is not None else min_pixels
        )
        self.video_max_pixels = (
            video_max_pixels if video_max_pixels is not None else max_pixels
        )
        self.max_num_frames = int(max_num_frames)
        self.fps = fps
        self.video_nframes = video_nframes
        if self.fps is not None and self.video_nframes is not None:
            raise ValueError("Qwen video inputs cannot specify both fps and video_nframes")
        self.reasoning_prompt = (
            reasoning_prompt.replace("\\n", "\n") if reasoning_prompt else None
        )

        self.processor = AutoProcessor.from_pretrained(
            pretrained,
            max_pixels=self.image_max_pixels,
            min_pixels=self.image_min_pixels,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained)
        self.system_prompt = system_prompt
        self.interleave_visuals = bool(interleave_visuals)
        self._config = self._model.config
        self.batch_size_per_gpu = 1

        if accelerator.num_processes > 1:
            self._model = accelerator.prepare_model(self._model, evaluation_mode=True)
            self._rank = accelerator.local_process_index
            self._world_size = accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    def response_cache_identity(self) -> Optional[dict]:
        identity = super().response_cache_identity()
        if identity is None:
            return None
        return {
            **identity,
            "flashpruner": {
                "checkpoint_sha256": _sha256_file(self._pruner_checkpoint),
                "retention_ratio": self.retention_ratio,
                "gamma": self.gamma,
                "early_exit_layers": self.early_exit_layers,
                "dtype": self._dtype_name,
            },
        }

    def _build_messages(self, contexts, visual_list):
        batched_messages = []
        for context, visuals in zip(contexts, visual_list):
            message = []
            if self.system_prompt:
                message.append({"role": "system", "content": self.system_prompt})
            if self.reasoning_prompt:
                context = context.strip() + self.reasoning_prompt

            processed_visuals = []
            if visuals is not None:
                for visual in visuals:
                    if isinstance(visual, str) and visual.endswith(
                        (".mp4", ".avi", ".mov")
                    ):
                        processed_visuals.append(
                            _build_video_content(
                                visual,
                                min_pixels=self.video_min_pixels,
                                max_pixels=self.video_max_pixels,
                                fps=self.fps,
                                nframes=self.video_nframes,
                            )
                        )
                    elif isinstance(visual, Image.Image):
                        processed_visuals.append(
                            {
                                "type": "image",
                                "image": self._encode_image_data_url(visual),
                                "max_pixels": self.image_max_pixels,
                                "min_pixels": self.image_min_pixels,
                            }
                        )
            if self.interleave_visuals:
                content = _interleave_visual_content(context, processed_visuals)
            else:
                content = processed_visuals + [
                    {"type": "text", "text": _strip_visual_placeholders(context)}
                ]
            message.append({"role": "user", "content": content})
            batched_messages.append(message)
        return batched_messages

    @torch.no_grad()
    def generate_until(self, requests: List[Instance]) -> List[str]:
        if not requests:
            return []

        def _collate(item):
            tokens = self.tokenizer.encode(item[0])
            return -len(tokens), item[0]

        re_orders = utils.Collator(
            [request.args for request in requests], _collate, grouping=True
        )
        answers = []
        for chunk in re_orders.get_batched(n=self.batch_size, batch_fn=None):
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task_name = task[0]
            task_split = split[0]
            visual_list = [
                doc_to_visual[0](self.task_dict[task_name][task_split][index])
                for index in doc_id
            ]
            gen_kwargs = dict(all_gen_kwargs[0])
            until = gen_kwargs.get(
                "until", [self.tokenizer.decode(self.eot_token_id)]
            )
            if isinstance(until, str):
                until = [until]
            if not isinstance(until, list):
                raise ValueError(
                    "Expected gen_kwargs['until'] to be str or list, "
                    f"got {type(until)}"
                )
            until = [item for item in until if item != "\n\n"]

            messages = self._build_messages(contexts, visual_list)
            texts = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs, video_processor_kwargs = (
                _process_vision_inputs(messages, self.max_num_frames)
            )
            inputs = self.processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                padding_side="right",
                return_tensors="pt",
                **video_processor_kwargs,
            )
            inputs = inputs.to(self.device)
            if inputs["input_ids"].size(0) != 1:
                raise RuntimeError(
                    "FlashPruner generation requires exactly one sample per forward call"
                )

            defaults = {
                "max_new_tokens": 32768,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
            }
            current = {**defaults, **gen_kwargs}
            num_beams = current.get("num_beams")
            if num_beams not in (None, 1):
                raise ValueError(
                    "FlashPruner lmms-eval integration supports greedy or sampling "
                    f"decoding only; num_beams={num_beams} is unsupported"
                )
            temperature = current.get("temperature")
            temperature = 0.0 if temperature is None else float(temperature)
            top_p = current.get("top_p")
            top_p = 1.0 if top_p is None else float(top_p)

            result = self.model.generate_with_flashpruner(
                dict(inputs),
                retention_ratio=self.retention_ratio,
                max_new_tokens=int(current["max_new_tokens"]),
                temperature=temperature,
                top_p=top_p,
                gamma=self.gamma,
                early_exit_layers=self.early_exit_layers,
            )
            answer = self.tokenizer.decode(
                result["token_ids"], skip_special_tokens=True
            )
            for terminator in until:
                if terminator:
                    answer = answer.split(terminator)[0]
            answers.append(answer)
            self.last_generation_metrics = result.get("metrics")
            self.cache_hook.add_partial(
                "generate_until", (contexts[0], gen_kwargs), answer
            )

        return re_orders.get_original(answers)

    def generate_until_multi_round(self, requests: List[Instance]) -> List[str]:
        raise NotImplementedError(
            "FlashPruner lmms-eval integration currently supports only single-round "
            "generate_until evaluation tasks."
        )
