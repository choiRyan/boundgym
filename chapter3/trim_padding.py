"""Run each log-prob forward at the row's own length instead of the batch's longest completion.

TRL pads the whole generation batch to its longest completion, then splits it by row without trimming. With
micro-batch 1, a 5k-token completion is therefore trained on at the width of the longest one (often the 16k cap).
Padding is masked out of the loss, so dropping it changes cost, not the objective.
"""
import torch
import torch.nn.functional as F


def spans(attention_mask, logits_to_keep):
    """(first real prompt column, completion columns to keep) for a chunk; prompts are left-padded, completions right."""
    split = attention_mask.size(1) - logits_to_keep
    prompt = attention_mask[:, :split].any(0).nonzero()
    comp = attention_mask[:, split:].any(0).nonzero()
    first = int(prompt[0]) if len(prompt) else max(split - 1, 0)
    keep = int(comp[-1]) + 1 if len(comp) else 1  # all masked (mask_truncated_completions): keep one column
    return first, keep


def trim_padding(trainer):
    """Patch `trainer` in place. Text-only: anything with image / MoE inputs goes through TRL's path untouched."""
    orig = trainer._get_per_token_logps_and_entropies

    def trimmed(model, input_ids, attention_mask, logits_to_keep, batch_size=None, compute_entropy=False,
                sampling_mask=None, **kw):
        if any(v is not None and v is not False for v in kw.values()):
            return orig(model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size,
                        compute_entropy=compute_entropy, sampling_mask=sampling_mask, **kw)
        n, width = input_ids.shape
        batch_size = batch_size or n
        logps, ents = [], []
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            first, keep = spans(attention_mask[s:e], logits_to_keep)
            end = width - logits_to_keep + keep
            lp, en, _ = orig(model, input_ids[s:e, first:end], attention_mask[s:e, first:end], keep,
                             batch_size=e - s, compute_entropy=compute_entropy,
                             sampling_mask=None if sampling_mask is None else sampling_mask[s:e, :keep])
            pad = (0, logits_to_keep - keep)
            logps.append(F.pad(lp, pad))  # padded positions are masked out everywhere downstream
            if compute_entropy:
                ents.append(F.pad(en, pad))
        return torch.cat(logps), torch.cat(ents) if compute_entropy else None, None

    trainer._get_per_token_logps_and_entropies = trimmed
    return trainer
