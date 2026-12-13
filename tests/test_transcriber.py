import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rechka.config import Config
from rechka.model import DECODER, ENCODER, JOINER, TOKENS
from rechka.transcriber import Transcriber, TranscriberError


def test_v4_configuration_and_one_stream_per_segment(tmp_path, monkeypatch):
    import rechka.transcriber as transcriber_module

    calls = []
    streams = []

    class FakeRecognizer:
        def create_stream(self):
            stream = SimpleNamespace(result=SimpleNamespace(text=""))
            stream.accept_waveform = lambda rate, samples: setattr(
                stream, "accepted", (rate, samples)
            )
            streams.append(stream)
            return stream

        def decode_stream(self, stream):
            stream.result.text = f"  segment {len(streams)}  "

    recognizer = FakeRecognizer()

    def from_transducer(**kwargs):
        calls.append(kwargs)
        return recognizer

    fake_sherpa = SimpleNamespace(
        OfflineRecognizer=SimpleNamespace(from_transducer=from_transducer)
    )
    monkeypatch.setattr(transcriber_module, "require_model", lambda _path: None)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)
    cfg = Config()
    cfg.model.dir = tmp_path
    cfg.model.threads = 2
    transcriber = Transcriber(cfg)

    assert calls == [{
        "encoder": str(tmp_path / ENCODER),
        "decoder": str(tmp_path / DECODER),
        "joiner": str(tmp_path / JOINER),
        "tokens": str(tmp_path / TOKENS),
        "num_threads": 2,
        "sample_rate": 16000,
        "feature_dim": 64,
        "decoding_method": "greedy_search",
        "model_type": "nemo_transducer",
        "provider": "cpu",
    }]
    first = np.zeros(1600, dtype=np.float32)
    second = np.ones(2400, dtype=np.float32)
    assert transcriber.transcribe(first) == "segment 1"
    assert transcriber.transcribe(second) == "segment 2"
    assert transcriber.transcribe(np.array([], dtype=np.float32)) == ""
    assert len(streams) == 2
    assert streams[0].accepted[0] == streams[1].accepted[0] == 16000
    assert streams[0].accepted[1] is first
    assert streams[1].accepted[1] is second


def test_missing_v4_model_is_a_transcriber_error(tmp_path):
    cfg = Config()
    cfg.model.dir = tmp_path / "missing"
    with pytest.raises(TranscriberError, match="GigaAM v4.*rechka download"):
        Transcriber(cfg)


def test_missing_sherpa_reinstall_keeps_the_current_python(tmp_path, monkeypatch):
    import rechka.transcriber as transcriber_module

    monkeypatch.setattr(transcriber_module, "require_model", lambda _path: None)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
    cfg = Config()
    cfg.model.dir = tmp_path
    with pytest.raises(TranscriberError, match="sherpa-onnx is not installed") as exc:
        Transcriber(cfg)
    assert f"--python {sys.version_info.major}.{sys.version_info.minor} ." in str(exc.value)
