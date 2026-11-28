from pathlib import Path

import pytest

from rechka.config import ConfigError, effective_summary, load_config


def test_defaults_without_file(tmp_path):
    cfg = load_config(tmp_path / "missing.toml")
    assert cfg.model.threads == 4
    assert cfg.audio.sample_rate == 16000
    assert cfg.im.framework == "auto"


def test_overrides(tmp_path):
    path = tmp_path / "rechka.toml"
    path.write_text(
        '[model]\ndir = "/tmp/model"\nthreads = 2\n[im]\nframework = "ibus"\n',
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.model.dir == Path("/tmp/model")
    assert cfg.model.threads == 2
    assert cfg.im.framework == "ibus"


def test_unknown_key_warned_and_ignored(tmp_path, capsys):
    path = tmp_path / "rechka.toml"
    path.write_text("[model]\nbogus = 1\nthreads = 2\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.model.threads == 2
    assert "ignoring unknown key 'model.bogus'" in capsys.readouterr().err


def test_unknown_section_warned_and_ignored(tmp_path, capsys):
    path = tmp_path / "rechka.toml"
    path.write_text(
        '[output]\nsinks = ["stdout"]\n[model]\nthreads = 3\n', encoding="utf-8"
    )
    cfg = load_config(path)
    assert cfg.model.threads == 3
    assert "ignoring unknown section '[output]'" in capsys.readouterr().err


def test_bad_sample_rate_rejected(tmp_path):
    path = tmp_path / "rechka.toml"
    path.write_text("[audio]\nsample_rate = 8000\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_v4_defaults_and_model_dir_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("RECHKA_MODEL_DIR", raising=False)
    path = tmp_path / "missing.toml"
    cfg = load_config(path)
    assert cfg.model.dir == tmp_path / "data" / "rechka" / "models" / "gigaam-v4"
    assert cfg.download.repository == "ivkiwi/phone-whisper"
    assert cfg.download.tag == "models-gigaam-v4"

    monkeypatch.setenv("RECHKA_MODEL_DIR", str(tmp_path / "env-model"))
    assert load_config(path).model.dir == tmp_path / "env-model"
    path.write_text(f'[model]\ndir = "{tmp_path / "explicit-model"}"\n')
    assert load_config(path).model.dir == tmp_path / "explicit-model"


def test_old_generated_download_defaults_migrate_in_memory_only(tmp_path, capsys):
    path = tmp_path / "rechka.toml"
    original = (
        f'[model]\ndir = "{tmp_path / "custom-v3-dir"}"\n'
        '[download]\nrepository = "dm1sh/rechka"\n'
        'tag = "model-gigaam-v3"\ninclude_vad = false\n'
    )
    path.write_text(original)
    cfg = load_config(path)
    assert cfg.model.dir == tmp_path / "custom-v3-dir"
    assert cfg.download.repository == "ivkiwi/phone-whisper"
    assert cfg.download.tag == "models-gigaam-v4"
    assert cfg.download.include_vad is False
    assert effective_summary(cfg)["download"]["tag"] == "models-gigaam-v4"
    assert path.read_text() == original
    assert "old GigaAM v3 defaults" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("values", "repository", "tag"),
    [
        ('repository = "custom/mirror"\ntag = "model-gigaam-v3"',
         "custom/mirror", "model-gigaam-v3"),
        ('repository = "dm1sh/rechka"\ntag = "custom-tag"',
         "dm1sh/rechka", "custom-tag"),
        ('repository = "dm1sh/rechka"', "dm1sh/rechka", "models-gigaam-v4"),
        ('tag = "model-gigaam-v3"', "ivkiwi/phone-whisper", "model-gigaam-v3"),
    ],
)
def test_custom_or_partial_download_settings_are_not_rewritten(
    tmp_path, capsys, values, repository, tag
):
    path = tmp_path / "rechka.toml"
    path.write_text(f"[download]\n{values}\n")
    cfg = load_config(path)
    assert (cfg.download.repository, cfg.download.tag) == (repository, tag)
    assert capsys.readouterr().err == ""


def test_generated_and_example_configs_use_v4_defaults(tmp_path, monkeypatch):
    from rechka.cli import SAMPLE_CONFIG

    monkeypatch.delenv("RECHKA_MODEL_DIR", raising=False)
    sample_path = tmp_path / "generated.toml"
    sample_path.write_text(SAMPLE_CONFIG)
    example_path = Path(__file__).parents[1] / "config.example.toml"
    for path in (sample_path, example_path):
        cfg = load_config(path)
        assert cfg.model.dir.name == "gigaam-v4"
        assert (cfg.download.repository, cfg.download.tag) == (
            "ivkiwi/phone-whisper", "models-gigaam-v4"
        )
