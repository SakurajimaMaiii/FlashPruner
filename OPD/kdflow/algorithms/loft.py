import torch
import torch.nn.functional as F

from kdflow.algorithms import register_algorithm


@register_algorithm("loft")
class LoFT:
    def __init__(self, strategy, student_model, teacher_lm_head, **kwargs):
        self.strategy = strategy
        self.args = strategy.args
        self.student = student_model
        self.teacher_lm_head = teacher_lm_head

    def training_step(self, micro_batch):
        student_loss_mask = micro_batch["stu_loss_mask"].bool()
        teacher_hiddens = micro_batch.get("teacher_hiddens")
        if teacher_hiddens is None:
            raise ValueError("LoFT requires teacher_hiddens from SGLang.")
        if isinstance(teacher_hiddens, list):
            teacher_hiddens = torch.cat(teacher_hiddens, dim=0)
        mm_kwargs = micro_batch.get("stu_multi_modal_inputs") or {}
        output = self.student(
            micro_batch["stu_input_ids"],
            attention_mask=micro_batch["stu_attn_mask"],
            allgather_logits=False,
            ring_attn_group=self.strategy.ring_attn_group,
            loss_mask=student_loss_mask,
            pruner_indices=micro_batch.get("pruner_indices"),
            **mm_kwargs,
        )
        full_hidden = output["hidden_states"][0]
        draft_hidden = output["draft_hidden_states"]
        if full_hidden.shape != draft_hidden.shape:
            raise ValueError("Full-depth and early-exit response hidden states differ in shape.")
        per_sample_counts = student_loss_mask.sum(dim=1).tolist()
        total_tokens = int(sum(per_sample_counts))
        if teacher_hiddens.shape[0] != total_tokens:
            raise ValueError(
                f"Teacher response tokens ({teacher_hiddens.shape[0]}) do not match student ({total_tokens})."
            )
        sample_ids = torch.repeat_interleave(
            torch.arange(student_loss_mask.shape[0], device=student_loss_mask.device),
            torch.tensor(per_sample_counts, device=student_loss_mask.device),
        )
        early_branch = torch.bernoulli(
            torch.full(
                (student_loss_mask.shape[0],),
                self.args.kd.loft_early_exit_probability,
                device=student_loss_mask.device,
            )
        ).bool()
        selected_hidden = torch.where(
            early_branch[sample_ids].unsqueeze(-1), draft_hidden, full_hidden
        )
        teacher_hiddens = teacher_hiddens.to(self.teacher_lm_head.weight)
        chunk_size = self.args.train.chunked_loss_size or 256
        loss_sum = torch.zeros((), device=selected_hidden.device, dtype=torch.float32)
        temperature = self.args.kd.kd_temperature
        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            student_chunk = selected_hidden[start:end]
            student_logits = self.student.model.lm_head(student_chunk, skip=False)
            teacher_logits = self.teacher_lm_head(teacher_hiddens[start:end])
            student_log_probs = F.log_softmax(
                student_logits.float() / temperature, dim=-1
            )
            teacher_probs = F.softmax(
                teacher_logits.float() / temperature, dim=-1
            )
            loss_sum = loss_sum + F.kl_div(
                student_log_probs,
                teacher_probs,
                reduction="none",
            ).sum(dim=-1).sum()
        avg_token_num = micro_batch["avg_micro_batch_token_num"]
        loss = loss_sum / avg_token_num
        branch_ratio = early_branch.float().mean()
        return {
            "train/loss": loss,
            "train/kd_loss": loss.detach(),
            "train/early_branch_ratio": branch_ratio.detach(),
            "metric_stats": {},
        }
