"""Generate shell completions from the argparse command tree.

``shtab`` understands the explicit commands, but not the top-level file
shorthand handled by our parser.  The small shell adapters below add that
shorthand without running Python, loading config, or starting the daemon on
Tab.  They use the same command names and transcribe options as the parser.
"""

from __future__ import annotations

import argparse
import copy
import shlex

import shtab


SUPPORTED_SHELLS = ("bash", "fish", "zsh")

# Quote Bash prefixes containing spaces, and let fish add the option prefix
# itself for --config=PATH / -oPATH rather than returning it twice.
PATH_COMPLETION = {
    **shtab.FILE,
    "bash": "_rechka_compgen_files",
    "fish": "(_rechka_complete_files)",
    "preamble": {
        "bash": '_rechka_compgen_files() { compgen -f -- "$1"; }',
        "fish": r"""function _rechka_complete_files
    set -l word (commandline -ct)
    if not contains -- -- (commandline -opc)
        set word (string replace -r '^--[^=]+=|^-o' '' -- "$word")
    end
    __fish_complete_path "$word"
end""",
    },
}

# --output accepts paths as well as stdout and the two input-method targets.
OUTPUT_COMPLETION = {
    "bash": "_rechka_output_files",
    "fish": "(_rechka_complete_outputs)",
    "zsh": "_rechka_complete_output",
    "preamble": {
        "bash": r'''_rechka_output_files() {
  compgen -W '- ibus fcitx5' -- "$1"
  compgen -f -- "$1"
}''',
        "fish": r'''function _rechka_complete_outputs
    _rechka_complete_files
    printf '%s\n' - ibus fcitx5
end''',
        "zsh": r'''_rechka_complete_output() {
  _alternative 'outputs:output target:(- ibus fcitx5)' 'files:file:_files'
}''',
    },
}


# Keep the shorthand token rules in these adapters aligned with
# cli._with_implicit_transcribe; command names and options come from the parser.
_BASH_ADAPTER = r"""
# A file may stand in for the transcribe command.
_shtab_rechka_pos_0_COMPGEN=_rechka_compgen_files

_rechka_complete() {
  # Readline splits --option=value around '='.  shtab expects the option and
  # value as consecutive words; normalise a local copy, not the command line.
  local -a _input_words=("${COMP_WORDS[@]}") _words=()
  local -i _input_cword=$COMP_CWORD removed=0 i
  for ((i=0; i<${#_input_words[@]}; i++)); do
    if (( i > 0 )) && [[ ${_input_words[i]} == = && ${_input_words[i-1]} == --* &&
                          ${COMP_LINE-} == *"${_input_words[i-1]}="* ]]; then
      if (( i == _input_cword )); then
        _words+=("")
      else
        ((removed+=1))
      fi
    else
      _words+=("${_input_words[i]}")
    fi
  done
  local -a COMP_WORDS=("${_words[@]}")
  local -i COMP_CWORD=$((_input_cword - removed))

  local -a command_names=(@COMMANDS@)
  local token name explicit_command=""
  local file_option=0 implicit=0 skip=0 after_double_dash=0 known separator=0 strip_separator=0
  for ((i=1; i<COMP_CWORD; i++)); do
    token=${COMP_WORDS[i]}
    if (( skip )); then
      skip=0
      continue
    fi
    if (( after_double_dash )); then
      known=0
      for name in "${command_names[@]}"; do [[ $token == "$name" ]] && known=1; done
      if (( file_option || ! known )); then
        implicit=1
      else
        strip_separator=$separator; explicit_command=$token
      fi
      break
    fi
    case "$token" in
      --) after_double_dash=1; separator=$i ;;
      --config) skip=1 ;;
      --config=*) ;;
      -o|--output) file_option=1; skip=1 ;;
      -o*|--output=*|--show-progress) file_option=1 ;;
      -h|--help|--version|--completion) break ;;
      -*) break ;;
      *)
        known=0
        for name in "${command_names[@]}"; do [[ $token == "$name" ]] && known=1; done
        if (( file_option || ! known )); then implicit=1; else explicit_command=$token; fi
        break ;;
    esac
  done
  (( file_option )) && implicit=1

  local current=${COMP_WORDS[COMP_CWORD]}
  # After --, a leading dash is part of a filename, not an option.
  if [[ $current == -* ]] && (( ! strip_separator )); then
    for ((i=1; i<COMP_CWORD; i++)); do
      if [[ ${COMP_WORDS[i]} == -- ]]; then
        COMPREPLY=()
        compopt -o filenames 2>/dev/null || :
        while IFS= read -r token; do COMPREPLY+=("$token"); done < <(compgen -f -- "$current")
        return
      fi
    done
  fi
  # argparse accepts the short output option and its value in one word.
  if [[ $current == -o?* && ( -z $explicit_command || $explicit_command == transcribe ) ]]; then
    COMPREPLY=()
    compopt -o filenames 2>/dev/null || :
    while IFS= read -r token; do COMPREPLY+=("-o$token"); done < <(_rechka_output_files "${current:2}")
    return
  fi

  # A config filename can itself be a command name (e.g. "status").  The
  # generated scanner otherwise mistakes it for a subcommand.
  for ((i=1; i+1<COMP_CWORD; i++)); do
    if [[ ${COMP_WORDS[i]} == --config ]]; then
      COMP_WORDS[i+1]=__rechka_config_value__
      ((i+=1))
    fi
  done
  if (( implicit )); then
    # Complete as if the user had explicitly typed "transcribe".
    COMP_WORDS=("${COMP_WORDS[0]}" transcribe "${COMP_WORDS[@]:1}")
    ((COMP_CWORD+=1))
  elif (( strip_separator )); then
    # The parser removes a leading -- before a known command.
    COMP_WORDS=("${COMP_WORDS[@]:0:strip_separator}" "${COMP_WORDS[@]:strip_separator+1}")
    ((COMP_CWORD-=1))
  fi
  _shtab_rechka "$@"
}

complete -F _rechka_complete rechka
"""


_FISH_ADAPTER = r"""
# Extend shtab's scanner to recognise the implicit transcribe command.
functions -e _rechka_shtab_scan
functions -c _shtab_rechka_scan _rechka_shtab_scan
function _shtab_rechka_scan
    _rechka_shtab_scan
    set -l tokens (commandline -opc)
    set -e tokens[1]
    set -l command_names @COMMANDS@
    set -l file_option 0
    set -l file_seen 0
    set -l skip 0
    set -l after_double_dash 0
    for token in $tokens
        if test $skip -eq 1
            set skip 0
            continue
        end
        if test $after_double_dash -eq 1
            if test $file_option -eq 0; and contains -- "$token" $command_names
                return
            end
            set file_seen 1
            break
        end
        switch "$token"
            case --
                set after_double_dash 1
            case --config
                set skip 1
            case '--config=*'
            case -o --output
                set file_option 1
                set skip 1
            case '-o*' '--output=*' --show-progress
                set file_option 1
            case -h --help --version --completion
                return
            case '-*'
                return
            case '*'
                if test $file_option -eq 0; and contains -- "$token" $command_names
                    return
                end
                set file_seen 1
                break
        end
    end
    if test $file_option -eq 1; or test $file_seen -eq 1
        set -g _shtab_rechka_cmdpath transcribe
        set -g _shtab_rechka_npos $file_seen
    end
end

# Before the first positional argument, offer filenames as well as commands.
complete -c rechka -n '_shtab_rechka_using; and test $_shtab_rechka_npos -eq 0' -ka '(_rechka_complete_files)'
"""


_ZSH_ADAPTER = r"""
# Before the first positional argument, offer filenames as well as commands.
functions[_rechka_shtab_commands]="$functions[_shtab_rechka_commands]"
_shtab_rechka_commands() {
  _rechka_shtab_commands
  _files
}

# The remaining file-shorthand arguments use the transcribe parser.
functions[_rechka_shtab_main]="$functions[_shtab_rechka]"
_shtab_rechka() {
  local -a command_names=(@COMMANDS@)
  local token
  local -i file_option=0 implicit=0 skip=0 after_double_dash=0 i j
  local -i separator=0 strip_separator=0 only_global
  # _arguments otherwise treats a dash-prefixed file after -- as an option.
  for ((i=2; i<CURRENT; i++)); do
    if [[ $words[i] == -- ]] && (( i == CURRENT - 1 )); then
      _files
      # A known command may also follow a top-level --, including after config.
      only_global=1
      for ((j=2; j<i; j++)); do
        case "$words[j]" in
          --config) ((j+=1)) ;;
          --config=*) ;;
          *) only_global=0 ;;
        esac
      done
      if (( only_global )); then _rechka_shtab_commands; fi
      return
    fi
  done
  for ((i=2; i<CURRENT; i++)); do
    token=$words[i]
    if (( skip )); then
      skip=0
      continue
    fi
    if (( after_double_dash )); then
      if (( file_option || ! ${command_names[(Ie)$token]} )); then
        implicit=1
      else
        strip_separator=$separator
      fi
      break
    fi
    case "$token" in
      --) after_double_dash=1; separator=$i ;;
      --config) skip=1 ;;
      --config=*) ;;
      -o|--output) file_option=1; skip=1 ;;
      -o*|--output=*|--show-progress) file_option=1 ;;
      -h|--help|--version|--completion) break ;;
      -*) break ;;
      *)
        (( file_option || ! ${command_names[(Ie)$token]} )) && implicit=1
        break ;;
    esac
  done
  (( file_option )) && implicit=1

  if (( implicit )); then
    local -a _rechka_words=("${words[@]}")
    local -i _rechka_current=$CURRENT
    local -a words=("${_rechka_words[1]}" transcribe "${_rechka_words[@]:1}")
    local -i CURRENT=$((_rechka_current + 1))
    _rechka_shtab_main "$@"
  elif (( strip_separator )); then
    # The parser removes a leading -- before a known command.
    local -a _rechka_words=("${words[@]}")
    local -i _rechka_current=$CURRENT
    _rechka_words[$strip_separator]=()
    local -a words=("${_rechka_words[@]}")
    local -i CURRENT=$((_rechka_current - 1))
    _rechka_shtab_main "$@"
  else
    _rechka_shtab_main "$@"
  fi
}
"""


def _parser_for_completion(parser: argparse.ArgumentParser) -> tuple[argparse.ArgumentParser, list[str]]:
    """Make shorthand options visible at the root, without changing parsing."""
    projected = copy.deepcopy(parser)
    subparsers = next(
        action for action in projected._actions if isinstance(action, argparse._SubParsersAction)
    )
    transcribe = subparsers.choices["transcribe"]
    root_options = {option for action in projected._actions for option in action.option_strings}
    for action in transcribe._actions:
        if action.option_strings and not root_options.intersection(action.option_strings):
            projected._add_action(action)
    return projected, list(subparsers.choices)


def _zsh_value_forms(parser: argparse.ArgumentParser, seen: set[int] | None = None) -> None:
    """Tell zsh that argparse accepts both --option=value and -oVALUE."""
    seen = set() if seen is None else seen
    for action in parser._actions:
        if id(action) in seen:
            continue
        seen.add(id(action))
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                _zsh_value_forms(child, seen)
        elif action.option_strings and action.nargs != 0:
            action.option_strings = [
                option + ("=" if option.startswith("--") else "+")
                for option in action.option_strings
            ]


def completion_script(parser: argparse.ArgumentParser, shell: str) -> str:
    """Return a completion script for the installed ``rechka`` executable."""
    if shell not in SUPPORTED_SHELLS:
        raise ValueError(f"Unsupported completion shell: {shell}")
    projected, command_names = _parser_for_completion(parser)
    names = shlex.join(command_names)
    if shell == "zsh":
        _zsh_value_forms(projected)
        # shtab calls/registers its root function at the end of the script;
        # install the adapter first so both eval and fpath autoload work.
        return shtab.complete(
            projected, shell=shell, preamble=_ZSH_ADAPTER.replace("@COMMANDS@", names)
        )
    script = shtab.complete(projected, shell=shell)
    adapter = {"bash": _BASH_ADAPTER, "fish": _FISH_ADAPTER}[shell]
    return script + "\n" + adapter.replace("@COMMANDS@", names)
