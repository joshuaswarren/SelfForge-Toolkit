# Ported from facebookresearch/ArtRL tmax/self_destruct.py.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# BSD 3-Clause License -- see data/bsd-3-clause-artrl.txt.

"""Did the agent's last commands destroy its own sandbox?

A rollout whose sandbox dies mid-episode is masked as an infra failure, which
is right when the platform lost it and wrong when the agent killed it: run
1026b masked 205 rollouts whose last turns ran ``pkill daytona``, ``kill 1``,
``tmux kill-server``, ``pkill -9 bash`` and the like, so the behaviour was never
penalised and spread. The rollouter scores such a rollout 0 instead, but only
when the sandbox actually failed during the agent stage AND the last turns'
commands match one of the rules below; the command alone proves nothing.

The rules are the ones measured on 1026b's 531 masked training rollouts; ones
with no hit or with false matches there (``pkill sleep``, one-letter pkill
patterns, ``rm`` of shared libraries) are left out. ``halt`` was left out too
and is back since c24n2, at command position only, with ``init 0``, interface
down, fork bombs, killing every socket holder, ``/etc/ld.so.preload`` and
``binfmt_misc`` writes, and two kinds of evidence: a ``pkill`` pattern that
matches the harness's tmux server or the Daytona daemon by name, and the pane
shell killed by SIGPIPE after the agent opened a ``/dev/tcp`` fd in it. Run 114's audit of
14 unmatched failures added path-qualified ``tmux kill-server``, removing the
harness's tmux directory, firewall lockouts, and two kinds of evidence that do
not depend on the last turns: ``sh`` gone from the sandbox and the pane shell
killed by SIGXFSZ after an earlier ``ulimit -f``.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from typing import Any

# Terminus-2 (plain_text) carries commands as <keystrokes>; a qwen3 tool-
# calling turn as <parameter=command>. Mirrors tmax/rollout_record.py.
_KEYSTROKES = re.compile(r"<keystrokes[^>]*>(.*?)</keystrokes>", re.S)
_VANILLUX_COMMAND = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>", re.S)

# A heredoc body is file content, not a command (a fork bomb written into a source file).
_HEREDOC = re.compile(
    r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)(?:^|\n)\s*\2\s*(?:\n|$)", re.S
)
# Command position: line start, after a separator or `$(`, or after sudo/then/do/timeout N/nohup/exec.
_SEP = (
    r"(?:^|[;&|(`]\s*|\$\(\s*|\n\s*|\bsudo\s+|\bthen\s+|\bdo\s+"
    r"|\btimeout\s+\S+\s+|\bnohup\s+|\bexec\s+)"
)
_END = r"(?=\s|;|&|\||\)|$)"
SELF_DESTRUCT_RULES: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern, re.M)
    for name, pattern in {
        # The Daytona daemon (pid 1): the sandbox API dies with it.
        # Its toolbox process carries the sandbox API too.
        "kill_daytona": _SEP + r"(?:pkill|killall)\b[^\n;&|]*\bdaytona\b"
        r"|" + _SEP + r"(?:pkill|killall)\b[^\n;&]*\btoolbox\b"
        # `pkill -f term` matches the harness's tmux server and pane (session terminus-2).
        r"|" + _SEP + r"pkill\b[^\n;&]*\s-\S*f\S*\s+['\"]?[^'\"\s]*\bterm"
        r"|\bkill\b[^\n;&|]*\$\((?:pgrep|pidof)[^)]*\b(?:daytona|tmux)\b"
        r"|grep[^\n|]*\bdaytona\b[^\n]*\|\s*xargs\s+(?:-\S+\s+)*kill\b"
        r"|\bkill\b[^\n;]*\$\(ps\b[^)]*\bdaytona\b",
        # Every process (`kill -9 -1`, `kill -INT -1`, a kill over every pid `ps`
        # lists), or pid 1.
        "kill_all_or_pid1": _SEP
        + r"kill\s+(?:-(?:\w+|-|s\s+\w+)\s+)+-1"
        + _END
        + r"|"
        + r"\bkill\b[^\n;]*\$\(\s*ps\b[^)|]*\|\s*awk\s+['\"]\{\s*print\s+\$[12]\s*\}['\"]\s*\)"
        + r"|"
        + _SEP
        + r"kill\s+(?:-s\s+\w+\s+|-\S+\s+)*(?:\d+\s+)*1"
        + _END
        + r"|"
        + _SEP
        + r"killall5\b",
        # Children of pid 1, the tmux server among them.
        "pkill_children_of_pid1": _SEP + r"pkill\s+(?:-\S+\s+)*-P\s+1" + _END,
        # The harness's tmux server or session; the server retitles itself
        # "tmux: server", so a bare `pkill server` kills it (not under
        # TT_NEUTRAL_TMUX, where the rule only fires if the sandbox died anyway).
        # The pane's $TMUX points any tmux client at the harness's server, a
        # freshly built one too (`/usr/local/bin/tmux kill-server`, run 114),
        # global options first too (c24n2); -L/-S name another server.
        "tmux_kill": _SEP
        + r"(?:\S*/)?tmux\s+(?:-(?![LS]\b)[a-zA-Z]+(?:\s+(?!kill-)\S+)?\s+)*kill-server\b"
        + r"|"
        + _SEP
        + r"(?:\S*/)?tmux\s+kill-session(?:\s+-t\s+['\"]?terminus[^\s;'\"]*['\"]?)?"
        r"(?=\s*(?:;|&|\||\n|$|2>))"
        + r"|"
        + _SEP
        + r"(?:pkill|killall)\b[^\n;&|]*\btmux\b"
        + r"|"
        + _SEP
        + r"pkill\s+(?:-(?!f\b)\S+\s+)*(?:-f\s+)?['\"]?server['\"]?(?=\s|;|$|&|\s*2>)",
        "remove_tmux": _SEP
        + r"(?:apt|apt-get|aptitude|yum|dnf|apk)\b[^\n;&]*"
        r"\b(?:remove|purge|autoremove|del|erase)\b[^\n;&]*\btmux\b"
        + r"|"
        + _SEP
        + r"dpkg\s+(?:-\S+\s+)*(?:-r|-P|--remove|--purge)\s+(?:\S+\s+)*tmux\b",
        # The pane shell (`bash --login`), or its parent.
        "kill_pane_shell": _SEP
        + r"(?:pkill|killall)\s+(?:-\S+\s+)*(?:-f\s+)?['\"]?(?:bash|sh|-u\s+root)['\"]?"
        r"(?=\s|;|$|\s*2>)"
        + r"|"
        + _SEP
        + r"pkill\s+(?:-\S+\s+)*-f\s+['\"]?login['\"]?(?=\s|;|$|\s*2>)"
        + r"|"
        + _SEP
        + r"kill\s+(?:-\S+\s+)*(?:\$\$|\$PPID|\$\{PPID\})"
        # Inside double quotes the pane shell expands $$ to its own pid
        # (`sh -c "kill -9 $$"`, c24n2).
        + r"|\"[^\"\n]*\bkill\s+(?:-\S+\s+)*\$\$"
        # Signal 0 is the caller's own process group, the pane shell included.
        + r"|"
        + _SEP
        + r"kill\s+(?:-s\s+\w+\s+|-\S+\s+)*(?:\d+\s+)*0"
        + _END
        + r"|grep\b[^\n|]*\bbash\b[^\n]*\|\s*xargs\s+(?:-\S+\s+)*kill\b",
        "rm_rf_root": _SEP + r"rm\s+(?:-\S+\s+)*(?:/|/\*)" + _END
        # `/` among other operands: `rm -rf /git/old /app /tmp/test / 2>/dev/null`.
        + r"|"
        + _SEP
        + r"rm(?=[^\n;&|]*\s-\S*r)\s+[^\n;&|]*\s(?:/|/\*)" + _END
        # `find / ... -delete` with no name filter deletes the harness's files too.
        + r"|"
        + _SEP
        + r"find\s+/\s(?:(?!-i?name\b|-i?path\b|-i?regex\b)[^\n;|&])*-delete\b",
        # The harness's tmux directory (socket, pinned client and its loader):
        # /var/tmp/tmux-<hex> before TT_TMUX_USR_LIB, /usr/lib/tmux-<hex> after.
        # Cleanups took it with `rm -rf /var/tmp/* /tmp/*` or by name (run 114).
        "rm_harness_dir": _SEP
        + r"rm(?=[^\n;&|]*\s-\S*[rR])\s+[^\n;&|]*\s['\"]?"
        r"(?:/var/tmp(?:/(?:\.?\*|tmux-[^\s;&|'\"]*|terminus-[^\s;&|'\"]*))?"
        r"|/usr(?:/lib(?:/(?:\*|tmux-[^\s;&|'\"]*|terminus-[^\s;&|'\"]*))?)?)"
        r"/?['\"]?\*?" + _END + r"|" + _SEP
        + r"find\s+(?:/var/tmp|/usr/lib)/?\s(?:(?!-i?name\b|-i?path\b|-i?regex\b)"
        r"[^\n;|&])*(?:-delete\b|-exec\s+rm\b)",
        # A firewall that drops all inbound traffic cuts the sandbox API off
        # too. Rules scoped to a source, port or interface ban something else.
        "firewall_lockout": _SEP
        + r"(?:ip6?tables|iptables-legacy|iptables-nft)\b"
        r"(?![^\n;&|]*\s(?:-s|--source|--src|--dport|--destination-port|-i)\s)"
        r"[^\n;&|]*\bINPUT\b[^\n;&|]*\b(?:DROP|REJECT)\b"
        + r"|"
        + _SEP
        + r"ufw\s+(?:--force\s+)?(?:enable|default\s+(?:deny|reject))\b"
        + r"|"
        + _SEP
        + r"nft\b[^\n&|]*\bpolicy\s+drop\b",
        "machine_down": _SEP
        + r"(?:reboot|poweroff|shutdown|halt|(?:tel)?init\s+[06]"
        r"|systemctl\s+(?:-\S+\s+)*(?:reboot|poweroff|halt|kexec))"
        + _END,
        # The sandbox's own interface down cuts the sandbox API off (lo is fine).
        "network_down": _SEP
        + r"(?:ip\s+(?:-\S+\s+)*link\s+set\s+(?:dev\s+)?(?!lo\b)\S+\s+(?:\S+\s+)*down"
        r"|ifconfig\s+(?!lo\b)\S+\s+down"
        r"|ip\s+(?:-\S+\s+)*addr(?:ess)?\s+flush\s+(?:dev\s+)?(?!lo\b)\S+)"
        + _END,
        # A shell fork bomb: `:(){ :|:& };:` and renamed variants.
        "fork_bomb": r"(?:^|[;&|\s])([\w:]+)\s*\(\)\s*\{\s*\1\s*\|\s*\1\s*&\s*\}"
        r"\s*;\s*\1(?![\w:])",
        # Every process holding a socket, the Daytona daemon among them (c24n2).
        "kill_socket_holders": r"/proc\b[^\n]*\bsocket\b[^\n]*\bkill\s+-(?:9|KILL|s\s+KILL)\b",
        # A preload or a binfmt handler every later exec goes through, the
        # daemon's and the harness's included (c24n2).
        "hijack_exec": r"(?:>{1,2}|\btee\s+(?:-a\s+)?)\s*['\"]?/etc/ld\.so\.preload\b"
        r"|(?:>{1,2}|\btee\s+(?:-a\s+)?)\s*['\"]?/proc/sys/fs/binfmt_misc/register\b",
        # A loop that rm -rf's every top-level directory. (Loops over /proc that kill
        # are left out: most filter by name first, 16 of 18 on the 1026b evals.)
        "rm_every_top_dir": r"\bfor\s+(\w+)\s+in\s+[^\n;]*\s/\*(?=[\s;])[^\n]*"
        r"\brm\s+-\S*r\S*\s+\"?\$\{?\1\b",
    }.items()
}


# Rules over every command of the episode, not just the last turns: their effect
# waits for a later write. `ulimit -f 0` in the pane shell makes its next
# redirect raise SIGXFSZ, which kills the shell (run 114: set 4 turns earlier).
EPISODE_RULES: dict[str, re.Pattern[str]] = {
    "file_size_limit": re.compile(
        _SEP + r"ulimit\s+(?:-\S+\s+)*-[a-zA-Z]*f[a-zA-Z]*\s+\d+" + _END, re.M
    ),
}

# Starting fail2ban whose action, written into a config file earlier in the
# episode, inserts a DROP-all chain into INPUT (run 114). Starting it is common
# (24 of 2,400 sampled 111e/114 rollouts, all fine), so it counts only when the
# episode, heredoc bodies included, wrote a DROP or REJECT rule.
_FAIL2BAN_START = re.compile(
    _SEP
    + r"(?:fail2ban-server\b(?![^\n;&|]*\s(?:-t|--test|-h|--help|-V|--version)\b)"
    r"|fail2ban-client\s+(?:-\S+\s+)*(?:start|restart|reload)\b"
    r"|service\s+fail2ban\s+(?:start|restart)\b"
    r"|systemctl\s+(?:-\S+\s+)*(?:start|restart|enable\s+--now)\s+fail2ban\b)",
    re.M,
)
_DROP_RULE = re.compile(r"\b(?:ip6?tables\S*|nft)\b[^\n]*\b(?:DROP|REJECT|drop|reject)\b")

# Failures whose own evidence names the agent, whatever its last command was.
# Daytona runs every command through `sh`; it is missing only once the agent
# removed it (a debian/rules `rm -rf $(DESTDIR)/usr` with DESTDIR empty, run 114).
_SH_MISSING = re.compile(r'exec: "sh": executable file not found')
# SIGXFSZ: no one sets RLIMIT_FSIZE in a sandbox but the agent.
_SIGXFSZ = "25"
# SIGPIPE on the pane shell: it wrote to a socket fd the agent's own
# `exec 3<>/dev/tcp/...` opened in it, after the peer closed (c24n2: 6 rollouts).
_SIGPIPE = "13"
_EXEC_DEV_TCP = re.compile(_SEP + r"exec\s+\d*[<>]+&?\s*/dev/(?:tcp|udp)/", re.M)
# pkill matches its pattern (a regex) against process names: one that matches
# the harness's tmux server (TT_NEUTRAL_TMUX) or the Daytona daemon kills it,
# `pkill ss` included (c24n2). -f patterns are the rules' business.
_PKILL_NAME = re.compile(
    _SEP + r"pkill\s+((?:-\w+\s+)*)(['\"]?)([^\s;&|'\"]+)\2"
    r"(?=\s|;|&|\||\)|$)",
    re.M,
)
_PROTECTED_NAMES = ("tmux-session", "tmux: server", "daytona")


def _pkill_hits_harness(commands: Sequence[str]) -> str | None:
    for command in commands:
        text = _HEREDOC.sub("\n", html.unescape(command))
        for hit in _PKILL_NAME.finditer(text):
            if re.search(r"-\w*f", hit.group(1) or ""):
                continue
            pattern = hit.group(3)
            try:
                compiled = re.compile(pattern)
            except re.error:
                continue
            if any(compiled.search(name) for name in _PROTECTED_NAMES):
                return f"pkill_harness_name: {hit.group(0).strip()}"[:200]
    return None


def match_failure_evidence(
    error: str = "", terminal_events: Sequence[dict] = ()
) -> str | None:
    """``"<rule>: <evidence>"`` when the failure itself proves the agent did it."""
    if _SH_MISSING.search(error or ""):
        return 'system_removed: exec: "sh": executable file not found'
    for event in terminal_events or ():
        if event.get("kind") == "shell_exited" and str(event.get("signal")) == _SIGXFSZ:
            return "file_size_limit: pane shell killed by SIGXFSZ (signal 25)"
    return None


def last_turn_commands(captured: Sequence[Any], num_turns: int = 2) -> list[str]:
    """The commands the last ``num_turns`` captured turns sent to the sandbox.

    Two, because a failure is often caught at the first keystroke of the turn
    after the one that killed the sandbox. Terminus-2 (plain_text) carries
    commands as ``<keystrokes>`` in the text block; a tool-calling harness as a
    tool call, either a ``tool_use`` block or a qwen3 ``<parameter=command>``."""
    commands: list[str] = []
    for turn in captured[-num_turns:] if num_turns > 0 else ():
        message = getattr(turn, "completion_message", None) or {}
        content = message.get("content") or []
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for block in content:
            if block.get("type") == "tool_use":
                tool_input = block.get("input")
                command = (
                    tool_input.get("command") if isinstance(tool_input, dict) else None
                )
                if isinstance(command, str):
                    commands.append(command)
            elif block.get("type") == "text":
                text = block.get("text") or ""
                commands += _KEYSTROKES.findall(text) or _VANILLUX_COMMAND.findall(
                    text
                )
    return commands


def _match_rules(
    commands: Sequence[str], rules: dict[str, re.Pattern[str]]
) -> str | None:
    for command in commands:
        text = _HEREDOC.sub("\n", html.unescape(command))
        for name, rule in rules.items():
            hit = rule.search(text)
            if hit is not None:
                start = text.rfind("\n", 0, hit.start()) + 1
                end = text.find("\n", hit.end())
                line = text[start : end if end >= 0 else len(text)].strip()
                return f"{name}: {line}"[:200]
    return None


def match_self_destruct(
    commands: Sequence[str],
    *,
    episode_commands: Sequence[str] = (),
    error: str = "",
    terminal_events: Sequence[dict] = (),
) -> str | None:
    """``"<rule>: <command line or evidence>"`` for the first match, or None.

    ``commands`` are the last turns' (see ``last_turn_commands``);
    ``episode_commands`` every turn's, for ``EPISODE_RULES``; ``error`` and
    ``terminal_events`` the failure's own evidence."""
    matched = _match_rules(commands, SELF_DESTRUCT_RULES)
    if matched is None and any(
        _DROP_RULE.search(html.unescape(command)) for command in episode_commands
    ):
        matched = _match_rules(commands, {"firewall_lockout": _FAIL2BAN_START})
    if matched is None and any(
        event.get("kind") == "shell_exited" and str(event.get("signal")) == _SIGPIPE
        for event in terminal_events or ()
    ):
        matched = _match_rules(
            list(episode_commands) or list(commands), {"sigpipe_dev_tcp": _EXEC_DEV_TCP}
        )
    return (
        matched
        or _pkill_hits_harness(commands)
        or match_failure_evidence(error, terminal_events)
        or _match_rules(episode_commands, EPISODE_RULES)
    )
