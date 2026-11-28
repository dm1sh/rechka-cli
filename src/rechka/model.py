"""GigaAM v4 model files: names, sizes and SHA-256 (same set as Android)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelFile:
    name: str
    size_bytes: int
    sha256: str


ENCODER = "gigaam_v4_e2e_rnnt_encoder_int8.onnx"
DECODER = "gigaam_v4_e2e_rnnt_decoder.onnx"
JOINER = "gigaam_v4_e2e_rnnt_joint.onnx"
TOKENS = "gigaam_v4_e2e_rnnt_tokens.txt"

# Phone Whisper's full-context v4 E2E RNN-T conversion, pinned to the same
# files as Rechka for Android: ivkiwi/phone-whisper@models-gigaam-v4.
FILES: tuple[ModelFile, ...] = (
    ModelFile(
        ENCODER,
        239_885_452,
        "55a182f536b0c61eb1bb67214600967858ba4646fb68fe3bcb70549029a65ad8",
    ),
    ModelFile(
        DECODER,
        4_600_129,
        "f665598c4e271dfe1641106751bf895dc02517c4ff98a35a2c2a7f2b6b990e17",
    ),
    ModelFile(
        JOINER,
        2_712_897,
        "0d7888efb5cc6a07d04c4bbe9a5fe87951d16abf687bc11fdfb2046cae753228",
    ),
    ModelFile(
        TOKENS,
        9_982,
        "4af4f59269ff664ea6a55838b12fa0cb5e07bd5e019202b4d38b3fbc9275e923",
    ),
)

TOTAL_BYTES = sum(f.size_bytes for f in FILES)

# Silero VAD model for segmentation. Not part of GigaAM; distributed with
# sherpa-onnx (asr-models release) and stored next to the GigaAM files.
VAD_FILE = ModelFile(
    "silero_vad.onnx",
    643_854,
    "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
)
VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    f"asr-models/{VAD_FILE.name}"
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Problem:
    name: str
    detail: str


def verify_model(model_dir: Path, full_hash: bool = False) -> list[Problem]:
    """Return a list of problems with the model in *model_dir* ([] = healthy)."""
    problems: list[Problem] = []
    if not model_dir.is_dir():
        return [Problem(str(model_dir), "model directory does not exist")]
    for expected in FILES:
        candidate = model_dir / expected.name
        if not candidate.is_file():
            problems.append(Problem(expected.name, "missing"))
            continue
        size = candidate.stat().st_size
        if size != expected.size_bytes:
            problems.append(
                Problem(expected.name, f"wrong size: {size} (expected {expected.size_bytes})")
            )
            continue
        if full_hash and sha256_of(candidate) != expected.sha256:
            problems.append(Problem(expected.name, "SHA-256 mismatch"))
    return problems


class ModelNotReadyError(RuntimeError):
    pass


def require_model(model_dir: Path) -> None:
    """Fast (size-only) gate used before loading the recognizer."""
    problems = verify_model(model_dir, full_hash=False)
    if problems:
        summary = "; ".join(f"{p.name}: {p.detail}" for p in problems)
        raise ModelNotReadyError(
            f"GigaAM v4 model in {model_dir} is not usable — {summary}. "
            "Run `rechka download` or point [model].dir at the GigaAM v4 files."
        )
