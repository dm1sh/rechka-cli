"""Contracts for the native bindings, plus an opt-in real speech smoke test."""

import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sherpa_onnx

from rechka.audiofile import decode_file
from rechka.config import Config
from rechka.segmentation import StreamingSegmenter, segment_waveform
from rechka.transcriber import Transcriber


def test_recognizer_arguments_match_the_installed_sherpa_api(tmp_path):
    # Check the arguments from our actual factory against the installed
    # sherpa-onnx signature without trying to load a nonexistent model.
    signature = inspect.signature(sherpa_onnx.OfflineRecognizer.from_transducer)
    recognizer = object()
    calls = []

    def check_signature(**kwargs):
        signature.bind(**kwargs)
        calls.append(kwargs)
        return recognizer

    api = SimpleNamespace(
        OfflineRecognizer=SimpleNamespace(from_transducer=check_signature)
    )
    cfg = Config()
    cfg.model.dir = tmp_path
    assert Transcriber._build(cfg, api) is recognizer
    assert calls[0]["model_type"] == "nemo_transducer"
    assert calls[0]["feature_dim"] == 64


def test_streaming_vad_uses_the_installed_native_config(tmp_path, monkeypatch):
    # VadModelConfig itself is native; intercept only the detector because
    # a real detector cannot be created without a real Silero model file.
    vad_path = tmp_path / "silero_vad.onnx"
    vad_path.touch()
    cfg = Config()
    cfg.model.dir = tmp_path
    detector = object()
    calls = []

    def check_config(native_config, buffer_size_in_seconds):
        assert isinstance(native_config, sherpa_onnx.VadModelConfig)
        calls.append((native_config, buffer_size_in_seconds))
        return detector

    monkeypatch.setattr(sherpa_onnx, "VoiceActivityDetector", check_config)
    segmenter = StreamingSegmenter(cfg)
    assert segmenter.using_vad
    assert segmenter._vad is detector
    assert len(calls) == 1
    native_config, buffer_size = calls[0]
    assert buffer_size == 120
    assert native_config.silero_vad.model == str(vad_path)
    assert native_config.silero_vad.window_size == 512
    assert native_config.sample_rate == cfg.audio.sample_rate


def test_real_native_speech_when_fixtures_are_provided():
    """Exercise both VAD paths and the real GigaAM recognizer without mocks."""
    model_dir = os.environ.get("RECHKA_TEST_MODEL_DIR")
    audio_file = os.environ.get("RECHKA_TEST_AUDIO")
    if not model_dir and not audio_file:
        pytest.skip("set RECHKA_TEST_MODEL_DIR and RECHKA_TEST_AUDIO for native speech")
    if not model_dir or not audio_file:
        pytest.fail("both RECHKA_TEST_MODEL_DIR and RECHKA_TEST_AUDIO are required")

    cfg = Config()
    cfg.model.dir = Path(model_dir).expanduser()
    cfg.model.threads = 1
    assert cfg.vad_model_path().is_file(), "Silero VAD model is missing"
    samples = decode_file(Path(audio_file).expanduser())
    assert samples.size, "the speech fixture is empty"

    file_segments = segment_waveform(samples, cfg)
    assert file_segments, "file VAD detected no speech in the fixture"

    streaming = StreamingSegmenter(cfg)
    assert streaming.using_vad, "streaming VAD fell back to fixed chunks"
    stream_segments = []
    for offset in range(0, samples.size, 512):
        stream_segments.extend(streaming.feed(samples[offset : offset + 512]))
    stream_segments.extend(streaming.flush())
    assert stream_segments, "streaming VAD detected no speech in the fixture"
    for segment in file_segments + stream_segments:
        assert segment.samples.dtype == np.float32
        assert np.isfinite(segment.samples).all()

    transcriber = Transcriber(cfg)
    assert transcriber.transcribe(np.array([], dtype=np.float32)) == ""
    assert any(transcriber.transcribe(segment.samples) for segment in file_segments)
