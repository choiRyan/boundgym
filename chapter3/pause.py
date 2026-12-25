"""Pause a run without losing work: on SIGTERM / SIGINT, finish the current step, checkpoint, stop.

  kill -TERM <train_grpo.py pid>     finish the step (minutes), save a full checkpoint, exit with code 75
  (send it again to quit at once; steps since the last checkpoint are then lost)
Continue with the same command plus --resume latest.
"""
import os, signal
from transformers import TrainerCallback

PAUSED_EXIT = 75  # EX_TEMPFAIL: not finished, run again


class PauseOnSignal(TrainerCallback):
    def __init__(self):
        self.requested = False

    def install(self):
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, self._handle)
        return self

    def _handle(self, signum, frame):
        if self.requested:
            os._exit(128 + signum)
        self.requested = True
        print("pause requested: will checkpoint and stop at the end of this step (signal again to quit now)", flush=True)

    def on_train_begin(self, args, state, control, **kw):
        self.install()  # here, not at import: vLLM is up by now, so nothing overrides the handlers

    def on_step_end(self, args, state, control, **kw):
        if self.requested:
            control.should_save = True
            control.should_training_stop = True
        return control
