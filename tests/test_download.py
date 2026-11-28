from pathlib import Path

import pytest

from rechka.config import Config
from rechka.download import build_items, download_item


def test_build_items_uses_config(tmp_path):
    cfg = Config()
    cfg.model.dir = tmp_path / "model"
    items = build_items(cfg)
    names = [item.spec.name for item in items]
    assert names[0] == "gigaam_v4_e2e_rnnt_encoder_int8.onnx"
    assert names[-1] == "silero_vad.onnx"
    for item in items[:-1]:
        assert item.url.startswith(
            "https://github.com/ivkiwi/phone-whisper/releases/download/models-gigaam-v4/"
        )
        assert item.dest.parent == tmp_path / "model"
    # VAD model has its own upstream (sherpa-onnx), stored next to GigaAM.
    assert "k2-fsa/sherpa-onnx" in items[-1].url
    assert items[-1].dest == tmp_path / "model" / "silero_vad.onnx"


def test_build_items_without_vad(tmp_path):
    cfg = Config()
    cfg.model.dir = tmp_path / "model"
    items = build_items(cfg, include_vad=False)
    assert len(items) == 4


def test_download_item_file_url_and_skip(tmp_path):
    from rechka.model import ModelFile, sha256_of

    source = tmp_path / "source.bin"
    source.write_bytes(b"hello rechka" * 100)
    spec = ModelFile(source.name, source.stat().st_size, sha256_of(source))
    dest = tmp_path / "dest" / source.name

    from rechka.download import DownloadItem

    item = DownloadItem(spec=spec, url=source.as_uri(), dest=dest)
    result = download_item(item)
    assert result.status == "downloaded"
    assert dest.read_bytes() == source.read_bytes()

    again = download_item(item)
    assert again.status == "skipped"


def test_build_items_allows_mirror_overrides(tmp_path):
    cfg = Config()
    cfg.model.dir = tmp_path / "model"
    cfg.vad.model = tmp_path / "custom-vad.onnx"
    items = build_items(cfg, repository="example/mirror", tag="v4-tag")
    assert all(
        item.url.startswith("https://github.com/example/mirror/releases/download/v4-tag/")
        for item in items[:-1]
    )
    assert items[-1].dest == cfg.vad.model
    assert "k2-fsa/sherpa-onnx" in items[-1].url


@pytest.mark.parametrize(
    ("contents", "expected_error"),
    [(b"bad", "size mismatch"), (b"evil", "SHA-256 mismatch")],
)
def test_failed_download_does_not_replace_verified_file(tmp_path, contents, expected_error):
    import hashlib

    from rechka.download import DownloadItem
    from rechka.model import ModelFile

    source = tmp_path / "source"
    source.write_bytes(contents)
    dest = tmp_path / "installed" / "model.bin"
    dest.parent.mkdir()
    dest.write_bytes(b"good")
    spec = ModelFile(dest.name, 4, hashlib.sha256(b"good").hexdigest())

    result = download_item(DownloadItem(spec, source.as_uri(), dest), force=True)
    assert result.status == "failed"
    assert expected_error in result.detail
    assert dest.read_bytes() == b"good"
    assert not dest.with_name(dest.name + ".part").exists()
