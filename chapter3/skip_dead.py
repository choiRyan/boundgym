"""Skip forward + backward for completions whose advantage is exactly 0.

When all 8 samples of a prompt get the same reward, every advantage in the group is 0 and so is its policy
gradient, but TRL still runs the full forward and backward for each one. Return a zero loss that is still attached to
the trainable parameters instead, so their grads are zeros (not None) and the optimizer behaves the same.
"""
SAFE_LOSSES = {"grpo", "bnpo", "dr_grpo", "dapo", "cispo"}


def can_skip(trainer):
    """Only when the loss is purely advantage-weighted: no KL, entropy bonus or MoE aux term."""
    return (trainer.beta == 0.0 and not trainer._entropy_bonus_enabled and not trainer.aux_loss_enabled
            and trainer.loss_type in SAFE_LOSSES)


def skip_dead_groups(trainer):
    """Patch `trainer` in place. `trainer.skipped_micro_batches` counts what was skipped."""
    trainer.skipped_micro_batches = 0
    if not can_skip(trainer):
        print("skip_dead_groups: loss has terms that don't scale with the advantage, not skipping")
        return trainer
    orig = trainer.compute_loss

    def compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs or not model.training or bool((inputs["advantages"] != 0).any()):
            return orig(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        trainer.skipped_micro_batches += 1
        return sum((p.sum() * 0.0).float() for p in model.parameters() if p.requires_grad)

    trainer.compute_loss = compute_loss
    return trainer
