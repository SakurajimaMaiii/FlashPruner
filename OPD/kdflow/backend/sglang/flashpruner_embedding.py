import random

import ray
import torch
from transformers import AutoProcessor

from flashpruner import FlashPrunerQwen2_5_VLForConditionalGeneration
from kdflow.utils.multimodal_utils import load_rgb_image


@ray.remote(num_cpus=1, num_gpus=0)
class FlashPrunerEmbeddingActor:
    def __init__(
        self,
        model_path,
        pruner_checkpoint,
        retention_ratios=(0.05, 0.10, 0.15, 0.20),
        pooling_size=32,
        window_size=16,
    ):
        self.retention_ratios = tuple(retention_ratios)
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = FlashPrunerQwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.float32,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        self.model.flash_pruner.config.pooling_size = pooling_size
        self.model.flash_pruner.config.window_size = window_size
        if pruner_checkpoint:
            self.model.load_flashpruner_checkpoint(pruner_checkpoint)
        self.model.model.language_model.layers = torch.nn.ModuleList([])
        self.model.lm_head = None
        self.model.eval()

    @torch.no_grad()
    def update_weights(self, state):
        if not state:
            return
        pruner_state = set()
        for name, value in state.items():
            if name.endswith("embed_tokens.weight"):
                embedding = self.model.get_input_embeddings().weight
                embedding.copy_(value.to(device=embedding.device, dtype=embedding.dtype))
            if "flash_pruner." in name:
                pruner_state[name.split("flash_pruner.", 1)[1]] = value
        if pruner_state:
            self.model.load_flashpruner_state_dict(pruner_state)

    @torch.no_grad()
    def prepare(self, prompt, image_data=None, retention_ratio=None):
        kwargs = {
            "text": [prompt],
            "padding": False,
            "return_tensors": "pt",
        }
        if image_data:
            if isinstance(image_data, str):
                image_data = [image_data]
            kwargs["images"] = [load_rgb_image(image) for image in image_data]
        inputs = self.processor(**kwargs)
        ratio = (
            float(retention_ratio)
            if retention_ratio is not None
            else random.choice(self.retention_ratios)
        )
        prepared = self.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            pixel_values_videos=inputs.get("pixel_values_videos"),
            video_grid_thw=inputs.get("video_grid_thw"),
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            second_per_grid_ts=inputs.get("second_per_grid_ts"),
            retention_ratio=ratio,
            prepare_only=True,
        )
        return {
            "input_embeds": prepared["inputs_embeds"][0].float().tolist(),
            "indices": prepared["indices"][0].cpu().tolist(),
            "retention_ratio": ratio,
        }
