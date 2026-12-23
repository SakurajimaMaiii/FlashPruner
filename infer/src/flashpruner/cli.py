import argparse
import json
from pathlib import Path

import torch
from transformers import AutoProcessor

from .modeling_qwen2_5_vl import FlashPrunerQwen2_5_VLForConditionalGeneration


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--pruner_checkpoint", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--messages", default=None)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--retention_ratio", type=float, default=0.10)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--gamma", type=int, default=6)
    parser.add_argument("--early_exit_layers", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--metrics_json", default=None)
    return parser


def load_messages(args):
    if args.messages:
        data = json.loads(Path(args.messages).read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data["messages"]
    content = []
    for image in args.image:
        content.append({"type": "image", "image": image})
    for video in args.video:
        content.append({"type": "video", "video": video})
    content.append({"type": "text", "text": args.prompt})
    return [{"role": "user", "content": content}]


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(to_device(item, device) for item in value)
    return value


def main():
    args = build_parser().parse_args()
    messages = load_messages(args)
    processor = AutoProcessor.from_pretrained(args.model_path)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    from qwen_vl_utils import process_vision_info

    image_inputs, video_inputs = process_vision_info(messages)
    processor_kwargs = {
        "text": [text],
        "padding": True,
        "return_tensors": "pt",
    }
    if image_inputs is not None:
        processor_kwargs["images"] = image_inputs
    if video_inputs is not None:
        processor_kwargs["videos"] = video_inputs
    inputs = processor(**processor_kwargs)
    dtype = getattr(torch, args.dtype)
    model = FlashPrunerQwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=dtype,
        attn_implementation=args.attention,
    )
    model.load_flashpruner_checkpoint(args.pruner_checkpoint)
    model.to(args.device)
    model.eval()
    inputs = to_device(dict(inputs), args.device)
    result = model.generate_with_flashpruner(
        inputs,
        retention_ratio=args.retention_ratio,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        gamma=args.gamma,
        early_exit_layers=args.early_exit_layers,
    )
    text_output = processor.tokenizer.decode(
        result["token_ids"], skip_special_tokens=True
    )
    if args.metrics_json:
        Path(args.metrics_json).write_text(
            json.dumps(result["metrics"], indent=2), encoding="utf-8"
        )
    print(text_output)


if __name__ == "__main__":
    main()
