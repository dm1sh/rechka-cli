from rechka.cli import build_parser


def parse(argv):
    return build_parser().parse_args(argv)


def test_transcribe_defaults():
    args = parse(["transcribe", "lecture.wav"])
    assert args.output is None
    assert args.show_progress is False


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


def test_missing_v4_model_is_reported_for_file_transcription(tmp_path, capsys):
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
    assert main(["transcribe", str(audio), "--config", str(config)]) == 1
    stderr = capsys.readouterr().err
    assert "GigaAM v4" in stderr
    assert "rechka download" in stderr
    assert "Traceback" not in stderr
