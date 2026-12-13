# rechka-cli

Offline Russian and English speech recognition for Linux from the command line.

`rechka-cli` is the Linux companion to [**Rechka for Android**](https://github.com/dm1sh/rechka).
Both projects use the same fully local recognition stack — GigaAM v4,
sherpa-onnx and Silero VAD — so audio never leaves the machine. The Android
app provides a floating microphone, a voice keyboard and file transcription
on a phone; this project provides the desktop/terminal equivalents:

- transcribe audio and video files;
- dictate into the focused application through IBus or Fcitx5;
- run a small background daemon controlled by `rechka start`, `rechka stop`
  and `rechka toggle` (ideal for a global hotkey).

## Features

- **Fully offline.** Recognition runs locally with GigaAM v4 on sherpa-onnx.
- **File transcription** with Silero VAD segmentation, or fixed 30-second
  chunks when VAD is disabled/unavailable.
- **Microphone dictation** through a long-lived daemon, so the model is
  loaded once instead of on every hotkey press.
- **IBus-first input method support**, including automatic switching to the
  Rechka input while dictating and back afterwards. Fcitx5 is supported
  through a typing fallback.
- **A few VAD windows of pre-roll** are passed to the recognizer before each
  detected speech segment, without re-sending audio from the previous
  segment. This reduces swallowed phrase beginnings.
- **One TOML config file** for the model location, microphone, VAD pause,
  dictionary, input-method framework and daemon behaviour.
- **Output routing** to stdout, a file, a directory, or an input-method
  engine.
- **Benchmark command** reporting startup time, realtime factor and time to
  first output, with and without VAD.

## Requirements

- Linux.
- CPython 3.11–3.15, managed with [uv](https://docs.astral.sh/uv/). The
  checkout defaults to 3.15. Python 3.15 requires sherpa-onnx 2.0 or later,
  including a compatible native build for your platform. Compatibility was
  tested with Python 3.15.0rc2 (not the final release).
- `ffmpeg` only if you need to decode non-WAV media (MP3, M4A, MP4, …).
  16 kHz mono WAV files work without it.
- For microphone capture, one of:
  - the `mic` extra (`sounddevice`) plus the system PortAudio library
    (Debian/Ubuntu: `libportaudio2`; Fedora: `portaudio`);
  - PipeWire's `pw-cat`, PulseAudio's `parec`, or ALSA's `arecord`.
- For the IBus engine, the distro GI bindings: Fedora
  `python3-gobject` + `ibus-libs`, Debian/Ubuntu `python3-gi` +
  `gir1.2-ibus-1.0`. The daemon can run the engine under the distro
  `python3`, so these do not have to be installed into the uv environment.

**Python 3.15 availability:** Testing used a package index that returned
sherpa-onnx 2.0.4 wheels with upload timestamps after 2026-09-14. An index
restricted to artifacts published through that date did not have the
required 2.0+ wheels; installation on 3.15 needs a compatible build to be
available.

## Install

Install the tool from a checkout:

```bash
git clone https://github.com/dm1sh/rechka-cli.git
cd rechka-cli
uv tool install --python 3.15 .
uv tool update-shell                      # configure future shells if needed
export PATH="$(uv tool dir --bin):$PATH"  # for the current shell
rechka --help
```

`uv tool install` creates an isolated tool environment and places the
`rechka` executable in uv's tool bin directory (usually `~/.local/bin`).
The explicit `--python 3.15` also selects 3.15 for the installed tool;
replace it with another supported version if preferred. `uv tool install`
does not necessarily use the checkout's `.python-version`.
Run `uv tool update-shell` before the temporary export: it updates shell
startup files only if the directory is not already on the current PATH. If
uv reports it is already on PATH but that setting is temporary, add the
directory to your shell configuration yourself. Check `command -v rechka`
before generating a systemd unit: the generator records the executable path
it finds.

Optional dependencies can be added to the tool environment from the checkout.
Choose one command; the last includes both options:

```bash
uv tool install --force --python 3.15 --with 'sounddevice>=0.5' .  # PortAudio microphone backend
uv tool install --force --python 3.15 --with 'PyGObject>=3.42' .   # IBus bindings in the tool environment
uv tool install --force --python 3.15 --with 'sounddevice>=0.5' --with 'PyGObject>=3.42' .
```

`--force` recreates the existing tool environment and can replace an
existing `rechka` executable in the tool bin directory. The required system
libraries from the requirements above are still needed. The distro Python
fallback is usually sufficient for IBus without installing PyGObject in
the tool environment.

### Shell completion

The package is named `rechka-cli`; its installed executable is `rechka`.
Generate a completion script on standard output with `rechka --completion`
followed by `bash`, `fish` or `zsh`. Neither generating nor using completion
requires a valid config, model files or a running daemon. It includes commands,
options and file paths, including the file-transcription shorthand.

To enable it for the current shell:

```bash
# Bash
source <(rechka --completion bash)

# Fish
rechka --completion fish | source

# Zsh, after compinit has been run
eval "$(rechka --completion zsh)"
```

For persistent completion, generate a file and arrange for your shell to
load it:

- **Bash:**
  ```bash
  mkdir -p ~/.local/share/rechka/completions
  rechka --completion bash > ~/.local/share/rechka/completions/rechka.bash
  ```
  Add `source ~/.local/share/rechka/completions/rechka.bash` to `~/.bashrc`.
- **Fish:**
  ```fish
  mkdir -p ~/.config/fish/completions
  rechka --completion fish > ~/.config/fish/completions/rechka.fish
  ```
  Fish loads the file automatically in new shells. If `XDG_CONFIG_HOME` is
  set, use `$XDG_CONFIG_HOME/fish/completions` instead.
- **Zsh:**
  ```zsh
  mkdir -p ~/.zsh/completions
  rechka --completion zsh > ~/.zsh/completions/_rechka
  ```
  Add the following to `~/.zshrc` **before** the existing `compinit` call
  (or include `compinit` as shown if it is not already configured):
  ```zsh
  fpath=(~/.zsh/completions $fpath)
  autoload -Uz compinit
  compinit
  ```

Restart the shell to load a saved script. Regenerate it after updating
`rechka` so its suggestions match the installed version.

The GigaAM model is deliberately **not** part of the Python package
(four files, ~247 MB). Download it once:

```bash
rechka download
rechka check
```

`download` fetches the four GigaAM v4 E2E RNN-T files from the GitHub
release configured in `[download]` (default: [Phone Whisper's v4 release](https://github.com/ivkiwi/phone-whisper/releases/tag/models-gigaam-v4),
`ivkiwi/phone-whisper` tag `models-gigaam-v4`). It also fetches the separate `silero_vad.onnx` from
[k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models)
unless VAD download is disabled. Each file is checked against its pinned
size and SHA-256 before installation; files already present and valid are
skipped. `rechka check` verifies the four GigaAM files (`--fast` checks
sizes only); it does not verify the VAD file. See `rechka download --help`
for `--repo`, `--tag`, `--force` and `--no-vad`.

By default the files live in `$XDG_DATA_HOME/rechka/models/gigaam-v4`,
or `~/.local/share/rechka/models/gigaam-v4` when `XDG_DATA_HOME` is unset.
`RECHKA_MODEL_DIR` overrides that default; an explicit `[model].dir` in
the configuration takes precedence over both.

### Updating the installed tool

From the checkout, pull the changes and reinstall the tool:

```bash
git pull --ff-only
uv tool install --force --python 3.15 .
```

Include any optional `--with` flags you used above; otherwise they will not
be retained in the recreated environment. If you previously generated a
systemd unit, run `rechka systemd install` again, then
`systemctl --user daemon-reload`; run `systemctl --user restart rechka.service`
after any model update. If you installed the IBus component, run `rechka im install` again
and restart IBus as described below. These steps refresh paths that may still
point to an older checkout-bound virtual environment.

### Upgrading from GigaAM v3

Update the installed tool as above. The v4 recognizer requires new files;
it cannot use the old v3 model. Run `rechka download` and `rechka check`,
then restart the daemon if it is running.

- An old generated config may explicitly pin the former `[download]` pair
  `dm1sh/rechka` / `model-gigaam-v3`. That **exact pair** is mapped to the
  v4 default for the current process, with a warning; the TOML file is not
  changed. To remove the warning, update both values to the new pair or
  remove them to use the defaults.
- Custom repositories, tags and explicit model/VAD paths are left intact.
  A custom download source must contain the four pinned v4 files. Use
  `rechka config show` to inspect the effective source and paths;
  command-line `--repo` / `--tag` also override the source for a download.
- If `[model].dir` or `RECHKA_MODEL_DIR` points to a v3-named directory,
  it is still used, and the v4 files will be stored there alongside the
  v3 files. Change the setting if you prefer a separate v4 directory.
  No v3 files are deleted automatically.

## Quick start

Transcribe a file to stdout (the `transcribe` command is optional):

```bash
rechka lecture.mp3
# Equivalent: rechka transcribe lecture.mp3
```

Choose the output explicitly:

```bash
rechka lecture.mp3 -o -              # stdout
rechka lecture.mp3 -o result.txt     # exact file
rechka lecture.mp3 -o ~/texts/       # ~/texts/lecture.txt
rechka lecture.mp3 -o ibus           # commit via IBus
rechka lecture.mp3 -o fcitx5         # commit via Fcitx5
```

All `transcribe` options also work with the shorthand, e.g.
`rechka --config my-config.toml lecture.mp3 --show-progress`. Command names
still take precedence: for a file named `status`, use `rechka ./status` or
`rechka transcribe status`. For a filename beginning with a dash, use
`rechka -- -recording.mp3` (put any options before `--`). See
`rechka transcribe --help` for all file options.

`-o`/`--output` accepts:

| Value | Meaning |
| --- | --- |
| omitted or `-` | print to stdout |
| `ibus` or `fcitx5` (any case) | send to that input-method engine |
| an existing directory | write `<source-file-stem>.txt` inside it |
| any other path | write exactly that file |

Progress is hidden by default. Add `--show-progress` to print it to stderr;
the transcript itself still goes to the selected output.

## Dictation daemon

Start the daemon and bind `toggle` to a desktop hotkey:

```bash
rechka serve       # foreground daemon
rechka toggle      # start/stop listening
rechka start       # start listening explicitly
rechka stop        # stop; the trailing phrase is flushed
rechka status      # daemon, microphone, model and IM status
rechka shutdown    # ask the daemon to exit
```

The daemon listens on `$XDG_RUNTIME_DIR/rechka.sock`. While listening, it
segments microphone audio with VAD, transcribes each completed segment,
applies the optional user dictionary, and commits the text through the
selected input-method engine.

With IBus, `start` remembers the current input, switches the session to
Rechka, and `stop` switches back after the final phrase has been committed.
If you change the input yourself while dictating, your choice is left
alone. `rechka status` reports this in `im_switch_active`,
`im_previous_engine` and `im_switch_detail`.

### Autostart with systemd

Install the user unit and enable it at login:

```bash
rechka systemd install
systemctl --user daemon-reload
systemctl --user enable --now rechka.service
```

The generated unit runs `rechka serve` as a plain background user service:
it does not block login, and failures are restarted by systemd without
affecting the rest of the session. Inspect it first with
`rechka systemd print`; regenerate it after upgrades with
`rechka systemd install`.

## Input methods

Detect what the current session uses:

```bash
rechka im detect
```

On `serve`, the daemon starts only the engine matching the detected
framework (`[im] framework = "auto"` by default; it can be pinned to
`ibus`, `fcitx5` or `none`).

### IBus

Install the Rechka IBus component once so GNOME/IBus can discover it:

```bash
rechka im install
systemctl --user daemon-reload
systemctl --user restart org.freedesktop.IBus.session.GNOME.service
# logging out and back in also works
```

You do **not** need to add Rechka in GNOME Settings → Keyboard → Input
Sources. That list only controls the Super+Space switcher; the daemon
activates the Rechka engine directly while dictating. If you added it
there earlier and do not want it in the switcher:

```bash
rechka im hide     # remove from the GNOME switcher only
rechka im unhide   # put it back
```

`rechka im uninstall` removes the installed IBus component. The IBus engine
is transparent to normal typing: dictated text is committed into the
focused application while Rechka is active; if another input is active,
text is queued in order and inserted when Rechka next gains focus.

### Fcitx5

A native Fcitx5 addon would be a compiled C++ module, so the Fcitx5 side
uses the available virtual-keyboard typing tool instead — `ydotool`,
`wtype` or `xdotool`, depending on the session. Text is committed into the
focused window; if no typing tool is available, commits are queued and
retried.

## Configuration

```bash
rechka config init   # write a commented sample config
rechka config path   # print the config path in use
rechka config show   # effective configuration as JSON
rechka check         # verify config, model files and IM detection
```

Default config location: `~/.config/rechka/rechka.toml` (or
`$RECHKA_CONFIG`, or `--config PATH`). The main sections are:

| Section | What it controls |
| --- | --- |
| `[model]` | GigaAM directory and recognizer thread count |
| `[audio]` | microphone device, sample rate and capture backend |
| `[vad]` | VAD enablement, model path, pause length, file chunking |
| `[text]` | user dictionary and the optional voice suffix |
| `[im]` | input-method framework: `auto`, `ibus`, `fcitx5`, `none` |
| `[daemon]` | whether the IM engine is started with the daemon |
| `[download]` | GitHub repository/tag for `rechka download` |

Unknown sections and keys are ignored with a warning; syntax and type
errors are reported. See `config.example.toml` for the annotated sample.

## Benchmark

```bash
rechka benchmark lecture.mp3 --runs 3
rechka benchmark lecture.mp3 --show-text
```

The report separates model startup from file decoding, then compares the
full pipeline with Silero VAD segmentation against fixed chunks: elapsed
time, ×-realtime ratio (and RTF), segment count, and time to first output.

## How it works

```text
file / microphone
    → decode or capture 16 kHz mono audio
    → Silero VAD segments (+ a few pre-roll windows, never re-sent)
    → GigaAM v4 recognition, one segment at a time
    → optional dictionary replacements
    → stdout / file / IBus / Fcitx5
```

The v4 model is the same full-context E2E RNN-T conversion used by Rechka
for Android. Recognition is offline and runs one completed segment at a
time; microphone capture is incremental but the model itself is not a
streaming recognizer. The recognizer is created once per file transcription,
and once per daemon lifetime for dictation. VAD segment samples are copied
out of sherpa-onnx before the native segment is popped from its queue.

## Development

```bash
uv run pytest
uv build
```

To test another supported interpreter, use e.g.
`uv run --locked --python 3.14 pytest`. Completion tests exercise Bash,
Fish and Zsh when installed; missing shells are skipped. To require all
three, run `RECHKA_REQUIRE_SHELLS=1 uv run pytest tests/test_completion.py`.

The native binding contract tests run by default. To also exercise the real
GigaAM recognizer and file/streaming Silero VAD, download the models as above
and supply a short WAV containing speech:

```bash
RECHKA_TEST_MODEL_DIR="$HOME/.local/share/rechka/models/gigaam-v4" \
RECHKA_TEST_AUDIO="/path/to/speech.wav" \
uv run --locked pytest tests/test_python_compatibility.py
```

The model directory must contain the four GigaAM files and `silero_vad.onnx`.
Without both environment variables the real-speech test is skipped. CI runs
the standard tests across Python 3.11–3.15 and a real-speech test on 3.15.

Project layout:

```text
src/rechka/
  cli.py            command-line interface
  completion.py     shell completion generation and shorthand handling
  daemon.py         background daemon and Unix-socket protocol
  pipeline.py       file-transcription pipeline
  segmentation.py   Silero VAD / fixed segmentation and pre-roll
  transcriber.py    sherpa-onnx GigaAM recognizer
  mic.py            microphone backends
  im.py             framework detection, engine lifecycle, GNOME helpers
  ibus_engine.py    IBus engine process
  fcitx5_engine.py  Fcitx5 typing engine
  engine_server.py  engine socket protocol and commit queue
  outputs.py        stdout/file/IM sinks
  config.py         TOML configuration
  model.py          model file verification
  download.py       model download from GitHub releases
  dictionary.py     user text replacements
  systemd.py        systemd --user unit
```

## Troubleshooting

- **`rechka check` says the model is missing or invalid** — run
  `rechka download`, or point `[model].dir` at an existing directory with
  the four GigaAM v4 files.
- **File mode uses fixed chunks** — the Silero VAD model was not found;
  check `[vad].model` or re-run `rechka download`.
- **No microphone backend** — install the `mic` extra plus PortAudio, or
  make sure `pw-cat`, `parec` or `arecord` is available.
- **Rechka is not offered by GNOME/IBus** — run `rechka im install`, then
  restart the GNOME IBus service or log out and back in. On Fedora the
  generated drop-in also forces `--cache none` so the user component is
  not shadowed by the system registry cache.
- **The IBus engine cannot load PyGObject in the tool environment** — install
  the distro packages (`python3-gobject`/`ibus-libs` on Fedora,
  `python3-gi`/`gir1.2-ibus-1.0` on Debian/Ubuntu); the daemon falls back
  to the distro `python3` for the engine, or reinstall the tool with the
  PyGObject `--with` option shown above.

## Related projects

- [Rechka for Android](https://github.com/dm1sh/rechka) — the original
  mobile app: floating microphone, voice keyboard and offline file
  transcription.
- [GigaAM](https://github.com/salute-developers/GigaAM) — the speech
  recognition model family; the v4 source is [ai-sage/GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4).
- [Phone Whisper](https://github.com/ivkiwi/phone-whisper/releases/tag/models-gigaam-v4)
  — the full-context v4 conversion used by both Rechka apps.
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) — the ONNX runtime
  used for recognition and VAD.
- [Silero VAD](https://github.com/snakers4/silero-vad) — voice activity
  detection.

## License

MIT.
