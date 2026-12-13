"""Exercise the generated scripts in the shells, not just their text."""

import os
import pty
import select
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rechka.cli import build_parser
from rechka.completion import completion_script


SHELLS = ("bash", "fish", "zsh")


def run_cli(*args, env=None, cwd=None):
    return subprocess.run(
        [sys.executable, "-m", "rechka", *args],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def require_shell(name):
    executable = shutil.which(name)
    if executable is None:
        if os.environ.get("RECHKA_REQUIRE_SHELLS") == "1":
            pytest.fail(f"{name} is required for completion tests")
        pytest.skip(f"{name} is not installed")
    return executable


@pytest.fixture(scope="module")
def scripts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("completion-scripts")
    # Invalid config must not affect generation or cause stderr warnings.
    invalid_config = directory / "bad.toml"
    invalid_config.write_text("[model\nnot valid TOML", encoding="utf-8")
    env = os.environ | {
        "HOME": str(directory),
        "RECHKA_CONFIG": str(invalid_config),
        "XDG_CONFIG_HOME": str(directory / "config"),
        "XDG_RUNTIME_DIR": str(directory / "runtime"),
    }
    paths = {}
    for shell in SHELLS:
        result = run_cli("--completion", shell, env=env, cwd=directory)
        assert result.returncode == 0, result.stderr
        assert result.stdout.startswith("#")
        assert result.stderr == ""
        paths[shell] = directory / f"completion.{shell}"
        paths[shell].write_text(result.stdout, encoding="utf-8")
    return paths


@pytest.fixture
def workspace(tmp_path):
    for name in ("recording.mp3", "voice sample.wav", "-recording.wav", "settings.toml", "c*"):
        (tmp_path / name).touch()
    (tmp_path / "audio folder").mkdir()
    (tmp_path / "audio folder" / "nested.wav").touch()
    # Used by fish/zsh autoload. Completion must not invoke the program.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "rechka"
    executable.write_text("#!/bin/sh\ntouch \"$RECHKA_COMPLETION_INVOKED\"\nexit 1\n")
    executable.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize("shell", SHELLS)
def test_generation_is_valid_shell_syntax_and_targets_installed_command(shell, scripts):
    executable = require_shell(shell)
    result = subprocess.run([executable, "-n", str(scripts[shell])], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    script = scripts[shell].read_text(encoding="utf-8")
    if shell == "bash":
        assert "complete -F _rechka_complete rechka" in script
    elif shell == "fish":
        assert "complete -c rechka" in script
    else:
        assert script.startswith("#compdef rechka\n")


@pytest.mark.parametrize(
    "argv",
    [["--completion"], ["--completion", ""], ["--completion", "powershell"], ["--completion=tcsh"]],
)
def test_missing_or_unsupported_shell_is_a_readable_argparse_error(argv, tmp_path):
    env = os.environ | {"RECHKA_CONFIG": str(tmp_path / "does-not-exist.toml")}
    result = run_cli(*argv, env=env, cwd=tmp_path)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--completion" in result.stderr
    assert "Traceback" not in result.stderr


def test_generation_skips_config_and_does_not_change_normal_parser(monkeypatch, capsys):
    from rechka import cli

    def fail_on_config(*args):
        pytest.fail("completion must exit before reading configuration")

    monkeypatch.setattr(cli, "_load_or_die", fail_on_config)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--config", "/invalid/config.toml", "--completion=bash"])
    assert exc.value.code == 0
    output = capsys.readouterr()
    assert output.out.startswith("#")
    assert output.err == ""

    parser = build_parser()
    for shell in SHELLS:
        assert completion_script(parser, shell)
    assert parser.parse_args(["lecture.wav", "-o", "result.txt"]).file == Path("lecture.wav")
    assert parser.parse_args(["--config", "status", "config", "show"]).config == Path("status")
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--output", "result.txt"])
    assert exc.value.code == 2


def test_help_mentions_completion(capsys):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    assert "--completion {bash,fish,zsh}" in capsys.readouterr().out


def bash_complete(script, cwd, words, *, line=None):
    shell = require_shell("bash")
    code = r'''
source "$SCRIPT"
COMP_WORDS=("$@")
COMP_CWORD=$(( ${#COMP_WORDS[@]} - 1 ))
_rechka_complete
printf '%s\n' "${COMPREPLY[@]}"
'''
    env = os.environ | {"SCRIPT": str(script), "COMP_LINE": line or " ".join(words)}
    env.pop("BASH_ENV", None)
    result = subprocess.run(
        [shell, "--noprofile", "--norc", "-c", code, "_", *words],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return {item for item in result.stdout.splitlines() if item}


def test_bash_candidates_and_file_shorthand(scripts, workspace):
    complete = lambda *words, line=None: bash_complete(scripts["bash"], workspace, words, line=line)
    assert {"transcribe", "config", "recording.mp3", "voice sample.wav"} <= complete("rechka", "")
    assert complete("rechka", "--completion", "") == set(SHELLS)
    assert complete("rechka", "--completion", "=", "f", line="rechka --completion=f") == {"fish"}
    assert {"init", "path", "show"} == complete("rechka", "config", "")
    assert {"detect", "install", "uninstall"} <= complete("rechka", "im", "")
    assert {"--system", "--exec-start"} <= complete("rechka", "im", "install", "--")
    assert "--fast" not in complete("rechka", "im", "install", "--")
    assert {"init", "path", "show"} == complete("rechka", "--config", "status", "config", "")
    assert "settings.toml" in complete("rechka", "--config", "sett")
    assert "audio folder/nested.wav" in complete("rechka", "audio folder/n")
    assert "recording.mp3" in complete("rechka", "transcribe", "rec")
    assert "recording.mp3" in complete("rechka", "benchmark", "rec")
    assert "voice sample.wav" in complete("rechka", "voice s")
    assert "--show-progress" in complete("rechka", "recording.mp3", "--")
    assert "--show-progress" in complete("rechka", "-o", "out.txt", "status", "--")
    assert {"ibus", "fcitx5"} <= complete("rechka", "-o", "")
    assert "-ofcitx5" in complete("rechka", "-ofc")
    assert "-recording.wav" in complete("rechka", "--", "-r")
    assert "-recording.wav" in complete("rechka", "transcribe", "--", "-r")


def fish_complete(script, cwd, line):
    shell = require_shell("fish")
    code = 'source "$argv[1]"; complete -C "$argv[2]"'
    env = os.environ | {"HOME": str(cwd), "XDG_CONFIG_HOME": str(cwd / "fish-config")}
    result = subprocess.run(
        [shell, "-c", code, "--", str(script), line],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return {item.split("\t", 1)[0] for item in result.stdout.splitlines()}


def test_fish_candidates_and_file_shorthand(scripts, workspace):
    complete = lambda line: fish_complete(scripts["fish"], workspace, line)
    assert {"transcribe", "config", "recording.mp3", "voice sample.wav"} <= complete("rechka ")
    assert complete("rechka --completion ") == set(SHELLS)
    assert "--completion=fish" in complete("rechka --completion=f")
    assert {"init", "path", "show"} == complete("rechka config ")
    assert {"detect", "install", "uninstall"} <= complete("rechka im ")
    assert {"--system", "--exec-start"} <= complete("rechka im install --")
    assert "--fast" not in complete("rechka im install --")
    assert {"init", "path", "show"} == complete("rechka --config status config ")
    assert "--config=settings.toml" in complete("rechka --config=sett")
    assert "audio folder/nested.wav" in complete(r"rechka audio\ folder/n")
    assert "recording.mp3" in complete("rechka transcribe rec")
    assert "recording.mp3" in complete("rechka benchmark rec")
    assert "voice sample.wav" in complete(r"rechka voice\ s")
    assert "--show-progress" in complete("rechka recording.mp3 --")
    assert "--show-progress" in complete(r"rechka c\* --show-p")
    assert "--show-progress" in complete("rechka -o out.txt status --")
    assert {"ibus", "fcitx5"} <= complete("rechka -o ")
    assert "--output=fcitx5" in complete("rechka --output=fc")
    assert "-ofcitx5" in complete("rechka -ofc")
    assert "-recording.wav" in complete("rechka -- -r")
    assert "-recording.wav" in complete("rechka transcribe -- -r")
    assert "path" in complete("rechka -- config pa")


def test_fish_script_can_be_sourced_twice_and_autoloaded(scripts, workspace):
    shell = require_shell("fish")
    target = workspace / "fish-config" / "fish" / "completions" / "rechka.fish"
    target.parent.mkdir(parents=True)
    shutil.copyfile(scripts["fish"], target)
    marker = workspace / "program-was-run"
    env = os.environ | {
        "HOME": str(workspace),
        "XDG_CONFIG_HOME": str(workspace / "fish-config"),
        "PATH": f"{workspace / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
        "RECHKA_COMPLETION_INVOKED": str(marker),
    }
    autoload = subprocess.run(
        [shell, "-c", 'complete -C "rechka --completion=f"'],
        cwd=workspace, env=env, text=True, capture_output=True,
    )
    assert autoload.returncode == 0, autoload.stderr
    assert "--completion=fish" in autoload.stdout
    assert autoload.stderr == ""
    again = subprocess.run(
        [shell, "-c", 'source "$argv[1]"; source "$argv[1]"; complete -C "rechka config pa"',
         "--", str(target)],
        cwd=workspace, env=env, text=True, capture_output=True,
    )
    assert again.returncode == 0, again.stderr
    assert again.stdout.startswith("path")
    assert again.stderr == ""
    assert not marker.exists()


class ShellSession:
    """Exercise Tab in a real interactive shell, without executing its buffer."""

    def __init__(self, shell, args, cwd, command):
        self.pending = b""
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            env = os.environ | {
                "HOME": str(cwd),
                "ZDOTDIR": str(cwd),
                "TERM": "dumb",
                "PATH": f"{cwd / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
                "RECHKA_COMPLETION_INVOKED": str(cwd / "program-was-run"),
            }
            os.chdir(cwd)
            os.execvpe(shell, [shell, *args], env)
        try:
            os.write(self.fd, command.encode())
            self.expect(b"\r\n__RECHKA_READY__\r\n")
            self.expect(b"__RECHKA_PROMPT__> ")
        except BaseException:
            self.close()
            raise

    def expect(self, needle, timeout=15):
        deadline = time.monotonic() + timeout
        while needle not in self.pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
                raise AssertionError(f"Shell did not emit {needle!r}: {self.pending[-3000:]!r}")
            try:
                chunk = os.read(self.fd, 65536)
            except OSError as exc:
                raise AssertionError(f"Shell exited early: {self.pending[-3000:]!r}") from exc
            if not chunk:
                raise AssertionError(f"Shell exited early: {self.pending[-3000:]!r}")
            self.pending += chunk
        before, self.pending = self.pending.split(needle, 1)
        return before

    def complete(self, line):
        os.write(self.fd, line.encode() + b"\t\x07")
        self.expect(b"__BUFFER_BEGIN__")
        buffer = self.expect(b"__BUFFER_END__\r\n").decode()
        self.expect(b"__RECHKA_PROMPT__> ")
        return buffer

    def close(self):
        # Interactive shells may ignore SIGTERM while waiting in ZLE.
        try:
            os.kill(self.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(self.pid, 0)
        os.close(self.fd)


def test_bash_completes_in_a_real_interactive_session(scripts, workspace):
    shell = require_shell("bash")
    command = (
        f"source {shlex.quote(str(scripts['bash']))}; "
        "_capture_rechka_test() { printf '\\n__BUFFER_BEGIN__%s__BUFFER_END__\\n' \"$READLINE_LINE\"; "
        "READLINE_LINE=''; READLINE_POINT=0; }; "
        r'''bind -x '"\C-g":_capture_rechka_test'; '''
        "PS1='__RECHKA_PROMPT__> '; printf '\\n__RECHKA_READY__\\n'\n"
    )
    session = ShellSession(shell, ["--noprofile", "--norc", "-i"], workspace, command)
    try:
        for line, expected in [
            ("rechka conf", "rechka config "),
            ("rechka config pa", "rechka config path "),
            ("rechka --config=status config pa", "rechka --config=status config path "),
            ("rechka --completion=f", "rechka --completion=fish "),
            ("rechka --config=sett", "rechka --config=settings.toml "),
            ("rechka rec", "rechka recording.mp3 "),
            ("rechka transcribe rec", "rechka transcribe recording.mp3 "),
            ("rechka benchmark rec", "rechka benchmark recording.mp3 "),
            ("rechka voi", r"rechka voice\ sample.wav "),
            ("rechka recording.mp3 --show-p", "rechka recording.mp3 --show-progress "),
            (r"rechka c\* --show-p", r"rechka c\* --show-progress "),
            ("rechka -o ib", "rechka -o ibus "),
            ("rechka --output=fc", "rechka --output=fcitx5 "),
            ("rechka -orec", "rechka -orecording.mp3 "),
            ("rechka -- config pa", "rechka -- config path "),
            ("rechka -- status --con", "rechka -- status --config "),
            ("rechka --config settings.toml -- conf", "rechka --config settings.toml -- config "),
            ("rechka -- -r", "rechka -- -recording.wav "),
        ]:
            assert session.complete(line) == expected, line
    finally:
        session.close()
    assert not (workspace / "program-was-run").exists()


@pytest.mark.parametrize("autoload", [False, True], ids=["eval", "fpath"])
def test_zsh_completes_in_a_real_interactive_session(scripts, workspace, autoload):
    shell = require_shell("zsh")
    if autoload:
        directory = workspace / "zsh-completions"
        directory.mkdir()
        shutil.copyfile(scripts["zsh"], directory / "_rechka")
        setup = f"fpath=({shlex.quote(str(directory))} $fpath); autoload -Uz compinit; compinit -D"
    else:
        setup = f"autoload -Uz compinit; compinit -D; eval \"$(cat {shlex.quote(str(scripts['zsh']))})\""
    command = (
        "unsetopt beep; " + setup + "; "
        "zstyle ':completion:*' menu no; "
        "function _capture_rechka_test { local saved=$BUFFER; BUFFER=''; CURSOR=0; zle -I; "
        "print -r -- \"__BUFFER_BEGIN__${saved}__BUFFER_END__\"; zle redisplay; }; "
        "zle -N _capture_rechka_test; bindkey '^G' _capture_rechka_test; "
        "PROMPT='__RECHKA_PROMPT__> '; print -r -- __RECHKA_READY__\n"
    )
    session = ShellSession(shell, ["-f"], workspace, command)
    try:
        for line, expected in [
            ("rechka conf", "rechka config "),
            ("rechka config pa", "rechka config path "),
            ("rechka im ins", "rechka im install "),
            ("rechka im install --sy", "rechka im install --system "),
            ("rechka systemd install --exec-s", "rechka systemd install --exec-start="),
            ("rechka --completion=f", "rechka --completion=fish "),
            ("rechka --config=sett", "rechka --config=settings.toml "),
            ("rechka --config status config pa", "rechka --config status config path "),
            ("rechka rec", "rechka recording.mp3 "),
            ("rechka transcribe rec", "rechka transcribe recording.mp3 "),
            ("rechka benchmark rec", "rechka benchmark recording.mp3 "),
            ("rechka voi", r"rechka voice\ sample.wav "),
            ("rechka recording.mp3 --show-p", "rechka recording.mp3 --show-progress "),
            (r"rechka c\* --show-p", r"rechka c\* --show-progress "),
            ("rechka -o ib", "rechka -o ibus "),
            ("rechka --output=fc", "rechka --output=fcitx5 "),
            ("rechka -orec", "rechka -orecording.mp3 "),
            ("rechka -- conf", "rechka -- config "),
            ("rechka -- config pa", "rechka -- config path "),
            ("rechka -- status --con", "rechka -- status --config="),
            ("rechka --config settings.toml -- conf", "rechka --config settings.toml -- config "),
            ("rechka -- -r", "rechka -- -recording.wav "),
            ("rechka transcribe -- -r", "rechka transcribe -- -recording.wav "),
        ]:
            assert session.complete(line) == expected, line
    finally:
        session.close()
    assert not (workspace / "program-was-run").exists()
