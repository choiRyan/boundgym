import os, signal, subprocess, sys
import pytest
pytest.importorskip("transformers")
CH3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chapter3")
sys.path.insert(0, CH3)
from transformers import TrainerControl
from pause import PauseOnSignal


def test_signal_saves_and_stops_at_step_end():
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        cb = PauseOnSignal().install()
        c = cb.on_step_end(None, None, TrainerControl())
        assert not c.should_save and not c.should_training_stop
        os.kill(os.getpid(), signal.SIGTERM)
        c = cb.on_step_end(None, None, TrainerControl())
        assert c.should_save and c.should_training_stop
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def test_second_signal_quits_now():
    code = ("import os,signal,sys,time; sys.path.insert(0, sys.argv[1]); from pause import PauseOnSignal\n"
            "PauseOnSignal().install()\n"
            "for _ in range(2): os.kill(os.getpid(), signal.SIGTERM); time.sleep(0.1)\n"
            "print('still alive')")
    r = subprocess.run([sys.executable, "-c", code, CH3], capture_output=True, text=True, timeout=120)
    assert r.returncode == 128 + signal.SIGTERM and "still alive" not in r.stdout
