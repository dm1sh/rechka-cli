from pathlib import Path

import pytest

from rechka.cli import build_parser


def parse(argv):
    return build_parser().parse_args(argv)


def test_transcribe_defaults():
    args = parse(["transcribe", "lecture.wav"])
    assert args.output is None
    assert args.show_progress is False


@pytest.mark.parametrize(
    ("shorthand", "explicit"),
    [
        (["lecture.mp3"], ["transcribe", "lecture.mp3"]),
        (["no-extension"], ["transcribe", "no-extension"]),
        (
            ["lecture.mp3", "-o", "result.txt", "--show-progress"],
            ["transcribe", "lecture.mp3", "-o", "result.txt", "--show-progress"],
        ),
        (
            ["-o", "transcribe", "--show-progress", "lecture.mp3"],
            ["transcribe", "-o", "transcribe", "--show-progress", "lecture.mp3"],
        ),
        (
            ["--output=result.txt", "--config=config.toml", "lecture.mp3"],
            ["transcribe", "--output=result.txt", "--config=config.toml", "lecture.mp3"],
        ),
        (
            ["--config", "status", "lecture.mp3"],
            ["transcribe", "--config", "status", "lecture.mp3"],
        ),
        (["--", "-recording.mp3"], ["transcribe", "--", "-recording.mp3"]),
        (["--", "--help"], ["transcribe", "--", "--help"]),
        (
            ["-o", "result.txt", "--", "-recording.mp3"],
            ["transcribe", "-o", "result.txt", "--", "-recording.mp3"],
        ),
        (
            ["-o", "result.txt", "--", "status"],
            ["transcribe", "-o", "result.txt", "--", "status"],
        ),
    ],
)
def test_file_shorthand_has_same_arguments_as_transcribe(shorthand, explicit):
    assert vars(parse(shorthand)) == vars(parse(explicit))
    assert parse(shorthand).command == "transcribe"


@pytest.mark.parametrize(
    "argv,command",
    [
        (["serve"], "serve"),
        (["toggle"], "toggle"),
        (["start"], "start"),
        (["stop"], "stop"),
        (["status"], "status"),
        (["--", "status"], "status"),
        (["shutdown"], "shutdown"),
        (["benchmark", "file.mp3"], "benchmark"),
        (["check", "--fast"], "check"),
        (["download", "--no-vad"], "download"),
        (["config", "show"], "config"),
        (["im", "detect"], "im"),
        (["im-engine", "ibus"], "im-engine"),
        (["systemd", "print"], "systemd"),
    ],
)
def test_existing_subcommands_still_take_precedence(argv, command):
    assert parse(argv).command == command


def test_file_named_like_a_command_can_be_disambiguated():
    for argv in (["./status"], ["transcribe", "status"]):
        args = parse(argv)
        assert args.command == "transcribe"
        assert args.file == Path("status")


@pytest.mark.parametrize(
    "argv",
    [
        ["--config", "custom.toml", "lecture.mp3"],
        ["lecture.mp3", "--config", "custom.toml"],
        ["--config", "custom.toml", "transcribe", "lecture.mp3"],
        ["transcribe", "--config", "custom.toml", "lecture.mp3"],
        ["--config", "custom.toml", "check"],
        ["check", "--config", "custom.toml"],
        ["--config", "custom.toml", "config", "show"],
        ["config", "--config", "custom.toml", "show"],
    ],
)
def test_config_before_or_after_subcommand_is_preserved(argv):
    assert parse(argv).config == Path("custom.toml")


def test_later_command_config_overrides_global_config():
    args = parse(["--config", "first.toml", "transcribe", "lecture.mp3", "--config", "second.toml"])
    assert args.config == Path("second.toml")


@pytest.mark.parametrize("argv", [[], ["--config"], ["-o"], ["--show-progress"]])
def test_missing_required_arguments_still_error(argv):
    with pytest.raises(SystemExit) as exc:
        parse(argv)
    assert exc.value.code == 2


def test_help_explains_file_shorthand(capsys):
    with pytest.raises(SystemExit) as exc:
        parse(["--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "rechka [--config CONFIG] FILE" in output
    assert "rechka lecture.mp3" in output
    assert "rechka transcribe --help" in output
    assert "./status" in output


def test_parser_uses_sys_argv_when_no_arguments_are_passed(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["rechka", "lecture.mp3", "-o", "result.txt"])
    args = build_parser().parse_args()
    assert args.command == "transcribe"
    assert args.file == Path("lecture.mp3")
    assert args.output == "result.txt"


@pytest.mark.parametrize("argv", [["lecture.mp3", "--help"], ["transcribe", "--help"]])
def test_transcribe_help_has_clean_usage(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        parse(argv)
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert output.startswith("usage: rechka transcribe ")
    assert "COMMAND ..." not in output
    assert "--show-progress" in output


def test_nested_command_help_has_clean_usage(capsys):
    with pytest.raises(SystemExit) as exc:
        parse(["config", "show", "--help"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("usage: rechka config show ")


def test_show_progress_flag():
    args = parse(["transcribe", "lecture.wav", "--show-progress"])
    assert args.show_progress is True


def test_output_flag_forms():
    assert parse(["transcribe", "a.wav", "-o", "-"]).output == "-"
    assert parse(["transcribe", "a.wav", "--output", "IBUS"]).output == "IBUS"


def test_im_engine_command_parses():
    args = parse(["im-engine", "ibus"])
    assert args.framework == "ibus"


def test_im_install_and_uninstall_parse():
    args = parse(["im", "install"])
    assert args.im_command == "install" and args.system is False
    args = parse(["im", "uninstall", "--system"])
    assert args.im_command == "uninstall" and args.system is True


def test_im_engine_ibus_flag_parses():
    args = parse(["im-engine", "ibus", "--ibus"])
    assert args.framework == "ibus" and args.ibus is True


def test_shorthand_dispatches_to_file_pipeline_with_options(tmp_path, monkeypatch):
    from rechka import cli

    config = tmp_path / "config.toml"
    config.write_text("[model]\nthreads = 2\n", encoding="utf-8")
    audio = tmp_path / "recording.mp3"
    calls = []

    def fake_transcribe(path, cfg, output, progress):
        calls.append((path, cfg.source, cfg.model.threads, output, progress))

    monkeypatch.setattr(cli, "transcribe_file", fake_transcribe)
    assert cli.main(["--config", str(config), str(audio), "-o", "result.txt", "--show-progress"]) == 0
    assert cli.main(["transcribe", str(audio), "--config", str(config), "-o", "result.txt", "--show-progress"]) == 0
    assert calls == [(audio, config, 2, "result.txt", True)] * 2


def test_shorthand_runs_file_pipeline_for_stdout_and_file(tmp_path, monkeypatch, capsys):
    import wave

    from rechka import cli, pipeline

    audio = tmp_path / "sample.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 1600)
    config = tmp_path / "config.toml"
    config.write_text("[vad]\nenabled = false\n", encoding="utf-8")

    class FakeTranscriber:
        def __init__(self, cfg):
            pass

        def transcribe(self, samples):
            assert len(samples) == 1600
            return "recognized text"

    monkeypatch.setattr(pipeline, "Transcriber", FakeTranscriber)
    assert cli.main([str(audio), "--config", str(config)]) == 0
    captured = capsys.readouterr()
    assert captured.out == "recognized text\n"
    assert captured.err == ""

    output = tmp_path / "result.txt"
    assert cli.main(["--config", str(config), "-o", str(output), str(audio), "--show-progress"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "100%" in captured.err
    assert output.read_text(encoding="utf-8") == "recognized text\n"


def test_missing_shorthand_file_reports_a_readable_error(tmp_path, capsys):
    from rechka.cli import main

    audio = tmp_path / "missing.mp3"
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    assert main([str(audio), "--config", str(config)]) == 1
    captured = capsys.readouterr()
    assert "No such file" in captured.err
    assert str(audio) in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("explicit", [False, True])
def test_missing_v4_model_is_reported_for_file_transcription(tmp_path, capsys, explicit):
    import wave

    from rechka.cli import main

    audio = tmp_path / "test.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 1600)
    config = tmp_path / "rechka.toml"
    config.write_text(f'[model]\ndir = "{tmp_path / "missing"}"\n[vad]\nenabled = false\n')
    command = ["transcribe"] if explicit else []
    assert main([*command, str(audio), "--config", str(config)]) == 1
    stderr = capsys.readouterr().err
    assert "GigaAM v4" in stderr
    assert "rechka download" in stderr
    assert "Traceback" not in stderr
