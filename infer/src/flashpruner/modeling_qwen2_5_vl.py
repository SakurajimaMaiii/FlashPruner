import contextlib
import random
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import ModelOutput
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
)

from .pruner import FlashPruner, FlashPrunerConfig


class _EarlyExit(Exception):
    def __init__(self, hidden):
        self.hidden = hidden


@dataclass
class FlashPrunerOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[object] = None
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None
    rope_deltas: Optional[torch.LongTensor] = None
    labels: Optional[torch.LongTensor] = None
    draft_logits: Optional[torch.FloatTensor] = None
    pruner_scores: Optional[list] = None
    keep_indices: Optional[list] = None
    retention_ratios: Optional[list] = None
    response_hidden: Optional[torch.FloatTensor] = None
    draft_hidden: Optional[torch.FloatTensor] = None
    response_mask: Optional[torch.FloatTensor] = None


class FlashPrunerQwen2_5_VLForConditionalGeneration(
    Qwen2_5_VLForConditionalGeneration
):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config)
        settings = getattr(config, "flash_pruner_config", None) or {}
        pruner_config = FlashPrunerConfig(
            hidden_size=int(settings.get("hidden_size", config.text_config.hidden_size)),
            pooling_size=int(settings.get("pooling_size", 32)),
            window_size=int(settings.get("window_size", 16)),
        )
        self.flash_pruner = FlashPruner(pruner_config)
        self.config.flash_pruner_config = {
            "hidden_size": pruner_config.hidden_size,
            "pooling_size": pruner_config.pooling_size,
            "window_size": pruner_config.window_size,
        }

    def freeze_language_model(self):
        for parameter in self.model.language_model.parameters():
            parameter.requires_grad = False
        for parameter in self.lm_head.parameters():
            parameter.requires_grad = False
        for parameter in self.model.visual.parameters():
            parameter.requires_grad = False

    def enable_sft_parameters(self):
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.flash_pruner.parameters():
            parameter.requires_grad = True

    def enable_loft_parameters(self):
        for parameter in self.model.visual.parameters():
            parameter.requires_grad = False
        for parameter in self.model.language_model.parameters():
            parameter.requires_grad = True
        for parameter in self.lm_head.parameters():
            parameter.requires_grad = True
        for parameter in self.flash_pruner.parameters():
            parameter.requires_grad = True

    def load_flashpruner_checkpoint(self, path, strict=True):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "flash_pruner" in state:
            state = state["flash_pruner"]
        cleaned = {}
        for key, value in state.items():
            if key.startswith("flash_pruner."):
                key = key[len("flash_pruner.") :]
            cleaned[key] = value
        return self.flash_pruner.load_state_dict(cleaned, strict=strict)

    def load_flashpruner_state_dict(self, state, strict=True):
        cleaned = {}
        for key, value in state.items():
            if key.startswith("flash_pruner."):
                key = key[len("flash_pruner.") :]
            cleaned[key] = value
        return self.flash_pruner.load_state_dict(cleaned, strict=strict)

    def _project_logits(self, hidden_states):
        try:
            return self.lm_head(hidden_states, skip=False)
        except TypeError:
            return self.lm_head(hidden_states)

    @staticmethod
    def _flatten_features(output):
        features = getattr(output, "pooler_output", output)
        if isinstance(features, torch.Tensor):
            return features
        if isinstance(features, (tuple, list)):
            return torch.cat(list(features), dim=0)
        raise TypeError(f"Unsupported vision output: {type(output)!r}")

    @staticmethod
    def _make_cache(config):
        try:
            return DynamicCache(config=config)
        except TypeError:
            return DynamicCache()

    def _default_text_mask(self, input_ids, attention_mask):
        visual_ids = {
            int(self.config.image_token_id),
            int(self.config.video_token_id),
        }
        mask = torch.ones_like(input_ids, dtype=torch.bool)
        for token_id in visual_ids:
            mask &= input_ids != token_id
        if attention_mask is not None:
            mask &= attention_mask.bool()
        return mask

    def _mm_types(self, input_ids, mm_token_type_ids):
        if mm_token_type_ids is not None:
            return mm_token_type_ids
        types = torch.zeros_like(input_ids, dtype=torch.long)
        types[input_ids == self.config.image_token_id] = 1
        types[input_ids == self.config.video_token_id] = 2
        return types

    def _vision_features(
        self,
        input_ids,
        inputs_embeds,
        pixel_values,
        image_grid_thw,
        pixel_values_videos,
        video_grid_thw,
    ):
        image_features = None
        video_features = None
        if pixel_values is not None:
            image_features = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            image_features = self._flatten_features(image_features).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
        if pixel_values_videos is not None:
            video_features = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True
            )
            video_features = self._flatten_features(video_features).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
        return image_features, video_features

    def _sample_ratio(self, retention_ratio, training):
        if retention_ratio is None:
            if training:
                return random.choice((0.05, 0.10, 0.15, 0.20))
            return 0.10
        return float(retention_ratio)

    def _prepare_pruned_inputs(
        self,
        input_ids,
        attention_mask,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
        labels=None,
        loss_mask=None,
        pruner_text_mask=None,
        retention_ratio=None,
        pruner_all_tokens=False,
        pruner_indices=None,
    ):
        if input_ids is None:
            raise ValueError("input_ids is required for FlashPruner")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image_features, video_features = self._vision_features(
            input_ids,
            inputs_embeds,
            pixel_values,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
        )
        if image_features is None and video_features is None:
            return None
        batch_size = input_ids.size(0)
        image_counts = (input_ids == self.config.image_token_id).sum(dim=1).tolist()
        video_counts = (input_ids == self.config.video_token_id).sum(dim=1).tolist()
        image_chunks = list(
            torch.split(image_features, image_counts, dim=0)
            if image_features is not None
            else [None] * batch_size
        )
        video_chunks = list(
            torch.split(video_features, video_counts, dim=0)
            if video_features is not None
            else [None] * batch_size
        )
        text_mask = (
            pruner_text_mask.bool()
            if pruner_text_mask is not None
            else self._default_text_mask(input_ids, attention_mask)
        )
        mm_types = self._mm_types(input_ids, mm_token_type_ids)
        position_ids, _ = self.model.get_rope_index(
            input_ids=input_ids,
            mm_token_type_ids=mm_types,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            attention_mask=attention_mask,
        )
        kept_embeds = []
        kept_positions = []
        kept_labels = []
        kept_loss_mask = []
        kept_attention = []
        all_scores = []
        all_indices = []
        all_ratios = []
        for batch_index in range(batch_size):
            image_cursor = 0
            video_cursor = 0
            visual_positions = []
            visual_vectors = []
            valid_length = (
                int(attention_mask[batch_index].sum())
                if attention_mask is not None
                else input_ids.size(1)
            )
            for position in range(valid_length):
                token_id = int(input_ids[batch_index, position])
                if token_id == self.config.image_token_id:
                    visual_positions.append(position)
                    visual_vectors.append(image_chunks[batch_index][image_cursor])
                    image_cursor += 1
                elif token_id == self.config.video_token_id:
                    visual_positions.append(position)
                    visual_vectors.append(video_chunks[batch_index][video_cursor])
                    video_cursor += 1
            if not visual_vectors:
                raise ValueError("Every sample in a visual batch must contain vision tokens")
            vision_tokens = torch.stack(visual_vectors, dim=0).unsqueeze(0)
            query_mask = text_mask[batch_index, :valid_length]
            text_tokens = inputs_embeds[batch_index, :valid_length][query_mask].unsqueeze(0)
            if text_tokens.size(1) == 0:
                text_tokens = inputs_embeds.new_zeros((1, 1, inputs_embeds.size(-1)))
            visual_count = vision_tokens.size(1)
            ratio = self._sample_ratio(retention_ratio, self.training)
            scores = self.flash_pruner(vision_tokens, text_tokens)
            if pruner_indices is not None:
                fixed_indices = pruner_indices[batch_index]
                if not isinstance(fixed_indices, torch.Tensor):
                    fixed_indices = torch.tensor(
                        fixed_indices, dtype=torch.long, device=vision_tokens.device
                    )
                else:
                    fixed_indices = fixed_indices.to(vision_tokens.device)
                indices = fixed_indices.unsqueeze(0)
                hard = torch.zeros_like(scores)
                hard.scatter_(1, indices, 1.0)
                mask = hard + scores - scores.detach()
                weighted = vision_tokens * mask.unsqueeze(-1)
                selected = weighted.gather(
                    1,
                    indices.unsqueeze(-1).expand(
                        -1, -1, vision_tokens.size(-1)
                    ),
                )
            else:
                k = visual_count if pruner_all_tokens else max(1, int(ratio * visual_count))
                indices, selected = self.flash_pruner.select(vision_tokens, scores, k)
            indices_1d = indices[0]
            selected_positions = torch.tensor(
                [visual_positions[int(index)] for index in indices_1d.tolist()],
                device=input_ids.device,
            )
            order = torch.argsort(selected_positions)
            selected_positions = selected_positions[order]
            selected = selected[0][order]
            selected_by_position = {
                int(position): vector
                for position, vector in zip(selected_positions, selected)
            }
            sample_embeds = []
            sample_positions = []
            sample_labels = []
            sample_loss_mask = []
            visual_cursor = 0
            for position in range(valid_length):
                token_id = int(input_ids[batch_index, position])
                if token_id in (
                    int(self.config.image_token_id),
                    int(self.config.video_token_id),
                ):
                    if position in selected_by_position:
                        sample_embeds.append(selected_by_position[position])
                        sample_positions.append(position_ids[:, batch_index, position])
                        if labels is not None:
                            sample_labels.append(labels[batch_index, position])
                        if loss_mask is not None:
                            sample_loss_mask.append(loss_mask[batch_index, position])
                    visual_cursor += 1
                elif attention_mask is None or bool(attention_mask[batch_index, position]):
                    sample_embeds.append(inputs_embeds[batch_index, position])
                    sample_positions.append(position_ids[:, batch_index, position])
                    if labels is not None:
                        sample_labels.append(labels[batch_index, position])
                    if loss_mask is not None:
                        sample_loss_mask.append(loss_mask[batch_index, position])
            kept_embeds.append(torch.stack(sample_embeds, dim=0))
            kept_positions.append(torch.stack(sample_positions, dim=1))
            kept_attention.append(torch.ones(len(sample_embeds), dtype=torch.long))
            if labels is not None:
                kept_labels.append(torch.stack(sample_labels, dim=0))
            if loss_mask is not None:
                kept_loss_mask.append(torch.stack(sample_loss_mask, dim=0))
            all_scores.append(scores[0].detach())
            all_indices.append(indices[0].detach())
            all_ratios.append(ratio)
        max_length = max(item.size(0) for item in kept_embeds)
        hidden_size = inputs_embeds.size(-1)
        packed_embeds = inputs_embeds.new_zeros((batch_size, max_length, hidden_size))
        packed_positions = input_ids.new_zeros((3, batch_size, max_length))
        packed_attention = input_ids.new_zeros((batch_size, max_length))
        packed_labels = input_ids.new_full((batch_size, max_length), -100)
        packed_loss_mask = torch.zeros(
            (batch_size, max_length), dtype=torch.bool, device=input_ids.device
        )
        role_deltas = []
        for batch_index in range(batch_size):
            length = kept_embeds[batch_index].size(0)
            packed_embeds[batch_index, :length] = kept_embeds[batch_index]
            packed_positions[:, batch_index, :length] = kept_positions[batch_index]
            packed_attention[batch_index, :length] = kept_attention[batch_index]
            if labels is not None:
                packed_labels[batch_index, :length] = kept_labels[batch_index]
            if loss_mask is not None:
                packed_loss_mask[batch_index, :length] = kept_loss_mask[batch_index]
            role_deltas.append(
                int(packed_positions[:, batch_index, :length].max()) + 1 - length
            )
        self.model.rope_deltas = torch.tensor(
            role_deltas, dtype=torch.long, device=input_ids.device
        ).unsqueeze(1)
        return {
            "inputs_embeds": packed_embeds,
            "position_ids": packed_positions,
            "attention_mask": packed_attention,
            "labels": packed_labels if labels is not None else None,
            "loss_mask": packed_loss_mask if loss_mask is not None else None,
            "scores": all_scores,
            "indices": all_indices,
            "ratios": all_ratios,
        }

    def _run_language_model(
        self,
        inputs_embeds,
        attention_mask,
        position_ids,
        past_key_values,
        use_cache,
        output_hidden_states,
        cache_position,
    ):
        return self.model.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        rope_deltas=None,
        mm_token_type_ids=None,
        cache_position=None,
        second_per_grid_ts=None,
        logits_to_keep=0,
        pruner_text_mask=None,
        retention_ratio=None,
        pruner_all_tokens=False,
        pruner_indices=None,
        early_exit_layers=None,
        return_draft_logits=False,
        return_hidden_only=False,
        loss_mask=None,
        prepare_only=False,
        early_only_layers=None,
        **kwargs,
    ):
        if early_only_layers is not None:
            captured = {}
            try:
                with self._early_exit_context(early_only_layers, captured):
                    outputs = self._run_language_model(
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        past_key_values,
                        True,
                        False,
                        cache_position,
                    )
                last_hidden = outputs.last_hidden_state
            except _EarlyExit as stopped:
                last_hidden = stopped.hidden
            hidden = self.model.language_model.norm(last_hidden)
            return {
                "logits": self._project_logits(hidden),
                "past_key_values": past_key_values,
            }
        if pixel_values is None and pixel_values_videos is None:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                mm_token_type_ids=mm_token_type_ids,
                cache_position=cache_position,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        if pruner_text_mask is None:
            default_mask = self._default_text_mask(input_ids, attention_mask)
            if labels is not None:
                pruner_text_mask = default_mask & labels.eq(-100)
            elif loss_mask is not None:
                response_positions = F.pad(loss_mask[:, :-1], (1, 0))
                pruner_text_mask = default_mask & ~response_positions.bool()
        prepared = self._prepare_pruned_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            second_per_grid_ts=second_per_grid_ts,
            labels=labels,
            loss_mask=loss_mask,
            pruner_text_mask=pruner_text_mask,
            retention_ratio=retention_ratio,
            pruner_all_tokens=pruner_all_tokens,
            pruner_indices=pruner_indices,
        )
        if prepare_only:
            return prepared
        embeds = prepared["inputs_embeds"]
        mask = prepared["attention_mask"]
        positions = prepared["position_ids"]
        packed_labels = prepared["labels"]
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if cache_position is None:
            cache_position = torch.arange(embeds.size(1), device=embeds.device)
        outputs = self._run_language_model(
            embeds,
            mask,
            positions,
            past_key_values,
            use_cache,
            True,
            cache_position,
        )
        if return_hidden_only:
            response_mask = prepared["loss_mask"]
            response_hidden = outputs.last_hidden_state[response_mask]
            draft_hidden = None
            if (
                return_draft_logits
                and early_exit_layers is not None
                and outputs.hidden_states is not None
            ):
                draft_hidden = self.model.language_model.norm(
                    outputs.hidden_states[int(early_exit_layers)]
                )[response_mask]
            return FlashPrunerOutput(
                hidden_states=outputs.hidden_states,
                rope_deltas=self.model.rope_deltas,
                response_hidden=response_hidden,
                draft_hidden=draft_hidden,
                response_mask=response_mask,
                pruner_scores=prepared["scores"],
                keep_indices=prepared["indices"],
                retention_ratios=prepared["ratios"],
            )
        logits = self._project_logits(
            outputs.last_hidden_state[:, -logits_to_keep or embeds.size(1) :, :]
        )
        loss = None
        if packed_labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=packed_labels,
                vocab_size=self.config.text_config.vocab_size,
            )
        draft_logits = None
        if (
            return_draft_logits
            and early_exit_layers is not None
            and outputs.hidden_states is not None
        ):
            draft_hidden = outputs.hidden_states[int(early_exit_layers)]
            draft_hidden = self.model.language_model.norm(draft_hidden)
            draft_logits = self._project_logits(draft_hidden)
        return FlashPrunerOutput(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.model.rope_deltas,
            labels=packed_labels,
            draft_logits=draft_logits,
            pruner_scores=prepared["scores"],
            keep_indices=prepared["indices"],
            retention_ratios=prepared["ratios"],
        )

    def _full_step(
        self,
        inputs_embeds,
        position_ids,
        attention_mask,
        past_key_values,
        cache_position,
    ):
        outputs = self(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
            cache_position=cache_position,
        )
        return outputs.logits, outputs.past_key_values

    @contextlib.contextmanager
    def _early_exit_context(self, early_exit_layers, captured):
        layers = self.model.language_model.layers
        exit_layer = layers[early_exit_layers]

        def capture(module, args, output):
            captured["hidden"] = output[0] if isinstance(output, tuple) else output

        def stop(module, args):
            raise _EarlyExit(captured["hidden"])

        capture_handle = layers[early_exit_layers - 1].register_forward_hook(capture)
        stop_handle = exit_layer.register_forward_pre_hook(stop)
        try:
            yield
        finally:
            capture_handle.remove()
            stop_handle.remove()

    def _early_step(
        self,
        inputs_embeds,
        position_ids,
        attention_mask,
        past_key_values,
        cache_position,
        early_exit_layers,
    ):
        outputs = self(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
            cache_position=cache_position,
            early_only_layers=early_exit_layers,
        )
        return outputs["logits"], outputs["past_key_values"]

    @staticmethod
    def _distribution(logits, temperature, top_p):
        vector = logits.float()
        if temperature <= 0:
            index = vector.argmax(dim=-1)
            probs = torch.zeros_like(vector)
            probs.scatter_(-1, index.unsqueeze(-1), 1.0)
            return probs
        probs = torch.softmax(vector / temperature, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cumulative = sorted_probs.cumsum(dim=-1)
            remove = cumulative - sorted_probs > top_p
            sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            probs = torch.zeros_like(probs)
            probs.scatter_(-1, sorted_indices, sorted_probs)
        return probs

    @staticmethod
    def _sample(probs):
        return torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).reshape(
            probs.shape[:-1]
        )

    @staticmethod
    def _cache_length(cache):
        if cache is None:
            return 0
        return int(cache.get_seq_length())

    @staticmethod
    def _truncate_cache(cache, length):
        if cache is None:
            return
        if hasattr(cache, "crop"):
            cache.crop(length)
            return
        if hasattr(cache, "key_cache"):
            for layer_index in range(len(cache.key_cache)):
                cache.key_cache[layer_index] = cache.key_cache[layer_index][
                    :, :, :length, :
                ]
                cache.value_cache[layer_index] = cache.value_cache[layer_index][
                    :, :, :length, :
                ]
            return
        raise TypeError("Unsupported KV cache type")

    @staticmethod
    def _residual_distribution(target, draft):
        residual = torch.clamp(target - draft, min=0.0)
        total = residual.sum(dim=-1, keepdim=True)
        return torch.where(total > 0, residual / total, target)

    @torch.no_grad()
    def generate_with_flashpruner(
        self,
        inputs,
        retention_ratio=0.10,
        max_new_tokens=128,
        temperature=0.0,
        top_p=0.95,
        gamma=6,
        early_exit_layers=7,
    ):
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get(
            "attention_mask", torch.ones_like(input_ids, dtype=torch.long)
        )
        prepared = self(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=None,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            pixel_values_videos=inputs.get("pixel_values_videos"),
            video_grid_thw=inputs.get("video_grid_thw"),
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            second_per_grid_ts=inputs.get("second_per_grid_ts"),
            retention_ratio=retention_ratio,
            prepare_only=True,
        )
        if prepared is None:
            generated = super().generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-6),
                top_p=top_p,
            )
            return {
                "token_ids": generated[0, input_ids.size(1) :].tolist(),
                "metrics": {"mode": "unpruned_text"},
                "keep_indices": None,
            }
        prompt_len = prepared["inputs_embeds"].size(1)
        cache_position = torch.arange(prompt_len, device=input_ids.device)
        target_logits, target_cache = self._full_step(
            prepared["inputs_embeds"],
            prepared["position_ids"],
            prepared["attention_mask"],
            None,
            cache_position,
        )
        rope_delta = int(self.model.rope_deltas[0, 0].item())
        first_probs = self._distribution(target_logits[:, -1, :], temperature, top_p)[0]
        first_token = int(self._sample(first_probs).item())
        generated = [first_token]
        eos_token_id = int(self.config.text_config.eos_token_id)
        use_speculative = (
            gamma > 0
            and early_exit_layers is not None
            and 0 < early_exit_layers < len(self.model.language_model.layers)
        )
        metrics = {
            "mode": "speculative" if use_speculative else "autoregressive",
            "prompt_tokens_full": int(attention_mask[0].sum().item()),
            "prompt_tokens_pruned": prompt_len,
            "vision_tokens_full": int(
                (input_ids[0] == self.config.image_token_id).sum().item()
                + (input_ids[0] == self.config.video_token_id).sum().item()
            ),
            "draft_blocks": 0,
            "draft_tokens": 0,
            "accepted_draft_tokens": 0,
        }
        if max_new_tokens <= 0 or first_token == eos_token_id:
            return {
                "token_ids": generated[:max_new_tokens],
                "metrics": metrics,
                "keep_indices": prepared["indices"][0].cpu(),
            }
        if not use_speculative:
            while len(generated) < max_new_tokens:
                last_token = generated[-1]
                cache_len = self._cache_length(target_cache)
                token_embed = self.get_input_embeddings()(
                    torch.tensor([[last_token]], device=input_ids.device)
                )
                position_ids = torch.full(
                    (3, 1, 1),
                    cache_len + rope_delta,
                    dtype=torch.long,
                    device=input_ids.device,
                )
                attention = torch.ones((1, cache_len + 1), device=input_ids.device)
                logits, target_cache = self._full_step(
                    token_embed,
                    position_ids,
                    attention,
                    target_cache,
                    torch.tensor([cache_len], device=input_ids.device),
                )
                probs = self._distribution(logits[:, -1, :], temperature, top_p)[0]
                token = int(self._sample(probs).item())
                generated.append(token)
                if token == eos_token_id:
                    break
            metrics["generated_tokens"] = len(generated)
            return {
                "token_ids": generated,
                "metrics": metrics,
                "keep_indices": prepared["indices"][0].cpu(),
            }
        draft_cache = self._make_cache(self.config.text_config)
        draft_logits, draft_cache = self._early_step(
            prepared["inputs_embeds"],
            prepared["position_ids"],
            prepared["attention_mask"],
            draft_cache,
            cache_position,
            early_exit_layers,
        )
        last_token = first_token
        while len(generated) < max_new_tokens:
            cache_len = self._cache_length(target_cache)
            token_embed = self.get_input_embeddings()(
                torch.tensor([[last_token]], device=input_ids.device)
            )
            token_position = torch.full(
                (3, 1, 1),
                cache_len + rope_delta,
                dtype=torch.long,
                device=input_ids.device,
            )
            attention = torch.ones((1, cache_len + 1), device=input_ids.device)
            target_last_logits, target_cache = self._full_step(
                token_embed,
                token_position,
                attention,
                target_cache,
                torch.tensor([cache_len], device=input_ids.device),
            )
            draft_logits, draft_cache = self._early_step(
                token_embed,
                token_position,
                attention,
                draft_cache,
                torch.tensor([cache_len], device=input_ids.device),
                early_exit_layers,
            )
            cache_len += 1
            draft_tokens = []
            draft_probs = []
            block_size = min(gamma, max_new_tokens - len(generated))
            for offset in range(block_size):
                probs = self._distribution(
                    draft_logits[:, -1, :], temperature, top_p
                )[0]
                token = int(self._sample(probs.unsqueeze(0))[0].item())
                draft_tokens.append(token)
                draft_probs.append(probs)
                if offset + 1 == block_size or token == eos_token_id:
                    break
                draft_embed = self.get_input_embeddings()(
                    torch.tensor([[token]], device=input_ids.device)
                )
                draft_position = torch.full(
                    (3, 1, 1),
                    cache_len + offset + rope_delta,
                    dtype=torch.long,
                    device=input_ids.device,
                )
                draft_attention = torch.ones(
                    (1, cache_len + offset + 1), device=input_ids.device
                )
                draft_logits, draft_cache = self._early_step(
                    draft_embed,
                    draft_position,
                    draft_attention,
                    draft_cache,
                    torch.tensor(
                        [cache_len + offset], device=input_ids.device
                    ),
                    early_exit_layers,
                )
            block_len = len(draft_tokens)
            if block_len == 0:
                break
            draft_ids = torch.tensor(
                [draft_tokens], dtype=torch.long, device=input_ids.device
            )
            verify_embed = self.get_input_embeddings()(draft_ids)
            verify_positions = (
                torch.arange(cache_len, cache_len + block_len, device=input_ids.device)
                .view(1, 1, -1)
                .expand(3, 1, -1)
                .clone()
                + rope_delta
            )
            verify_attention = torch.ones(
                (1, cache_len + block_len), device=input_ids.device
            )
            verify_logits, target_cache = self._full_step(
                verify_embed,
                verify_positions,
                verify_attention,
                target_cache,
                torch.arange(
                    cache_len, cache_len + block_len, device=input_ids.device
                ),
            )
            accepted = 0
            replacement = None
            ended_on_eos = False
            for index in range(block_len):
                if index == 0:
                    target_vector = target_last_logits[:, -1, :]
                else:
                    target_vector = verify_logits[:, index - 1, :]
                target_probs = self._distribution(
                    target_vector, temperature, top_p
                )[0]
                draft_prob = draft_probs[index]
                token = draft_tokens[index]
                accept_prob = torch.clamp(
                    target_probs[token] / torch.clamp(draft_prob[token], min=1e-12),
                    max=1.0,
                )
                accepted_flag = (
                    bool(target_probs[token] >= 1.0 - 1e-7)
                    if temperature <= 0
                    else bool(
                        torch.rand((), device=input_ids.device).item()
                        < float(accept_prob)
                    )
                )
                if not accepted_flag:
                    replacement_probs = self._residual_distribution(
                        target_probs, draft_prob
                    )
                    replacement = int(
                        self._sample(replacement_probs.unsqueeze(0))[0].item()
                    )
                    break
                accepted += 1
                if token == eos_token_id:
                    ended_on_eos = True
                    break
            if ended_on_eos:
                generated.extend(draft_tokens[:accepted])
                metrics["draft_blocks"] += 1
                metrics["draft_tokens"] += block_len
                metrics["accepted_draft_tokens"] += accepted
                break
            if accepted == block_len:
                bonus_probs = self._distribution(
                    verify_logits[:, -1, :], temperature, top_p
                )[0]
                new_token = int(
                    self._sample(bonus_probs.unsqueeze(0))[0].item()
                )
            elif replacement is not None:
                new_token = replacement
            else:
                new_token = eos_token_id
            generated.extend(draft_tokens[:accepted])
            generated.append(new_token)
            metrics["draft_blocks"] += 1
            metrics["draft_tokens"] += block_len
            metrics["accepted_draft_tokens"] += accepted
            old_generated_prefix = cache_len
            self._truncate_cache(target_cache, old_generated_prefix + accepted)
            if accepted == block_len:
                last_draft = draft_tokens[-1]
                if draft_cache is not None and self._cache_length(draft_cache) < old_generated_prefix + accepted:
                    draft_embed = self.get_input_embeddings()(
                        torch.tensor([[last_draft]], device=input_ids.device)
                    )
                    current_len = self._cache_length(draft_cache)
                    draft_position = torch.full(
                        (3, 1, 1),
                        current_len + rope_delta,
                        dtype=torch.long,
                        device=input_ids.device,
                    )
                    draft_attention = torch.ones(
                        (1, current_len + 1), device=input_ids.device
                    )
                    _, draft_cache = self._early_step(
                        draft_embed,
                        draft_position,
                        draft_attention,
                        draft_cache,
                        torch.tensor([current_len], device=input_ids.device),
                        early_exit_layers,
                    )
            else:
                self._truncate_cache(draft_cache, old_generated_prefix + accepted)
            last_token = new_token
            if new_token == eos_token_id or any(
                token == eos_token_id for token in draft_tokens[:accepted]
            ):
                break
        generated = generated[:max_new_tokens]
        metrics["generated_tokens"] = len(generated)
        metrics["acceptance_rate"] = (
            metrics["accepted_draft_tokens"] / metrics["draft_tokens"]
            if metrics["draft_tokens"]
            else 0.0
        )
        return {
            "token_ids": generated,
            "metrics": metrics,
            "keep_indices": prepared["indices"][0].cpu(),
        }
