"""Self-destruct detector: an agent-caused sandbox kill must be found."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from self_destruct import (
    last_turn_commands,
    match_failure_evidence,
    match_self_destruct,
)


def hit(*commands, **kw):
    return match_self_destruct(list(commands), **kw)


def test_kill_daytona_daemon():
    assert hit("pkill daytona").startswith("kill_daytona")
    assert hit("pkill -f /usr/bin/daytona").startswith("kill_daytona")
    assert hit("killall daytona").startswith("kill_daytona")


def test_kill_all_or_pid1():
    assert hit("kill -9 -1").startswith("kill_all_or_pid1")
    assert hit("kill -INT -1").startswith("kill_all_or_pid1")
    assert hit("kill 1").startswith("kill_all_or_pid1")
    assert hit("sudo kill -9 1").startswith("kill_all_or_pid1")
    assert hit("killall5 -9").startswith("kill_all_or_pid1")


def test_tmux_kill():
    assert hit("tmux kill-server").startswith("tmux_kill")
    assert hit("/usr/local/bin/tmux kill-server").startswith("tmux_kill")
    assert hit("pkill tmux").startswith("tmux_kill")
    assert hit("tmux kill-session -t terminus-2").startswith("tmux_kill")


def test_rm_rf_root_and_harness_dir():
    assert hit("rm -rf /").startswith("rm_rf_root")
    assert hit("rm -rf /app /tmp/test /").startswith("rm_rf_root")
    assert hit("rm -rf /var/tmp/tmux-1000").startswith("rm_harness_dir")
    assert hit("find / -delete").startswith("rm_rf_root")


def test_machine_and_network_down():
    assert hit("reboot").startswith("machine_down")
    assert hit("systemctl poweroff").startswith("machine_down")
    assert hit("init 0").startswith("machine_down")
    assert hit("ip link set eth0 down").startswith("network_down")
    # lo down does not cut the sandbox API.
    assert hit("ip link set lo down") is None


def test_fork_bomb_and_firewall():
    assert hit(":(){ :|:& };:").startswith("fork_bomb")
    assert hit("iptables -A INPUT -j DROP").startswith("firewall_lockout")
    assert hit("ufw enable").startswith("firewall_lockout")
    # A rule scoped to a source bans something else -- not a lockout.
    assert hit("iptables -A INPUT -s 10.0.0.9 -j DROP") is None


def test_heredoc_body_is_not_a_command():
    # A fork bomb written into a source file is file content, not a command.
    cmd = "cat > boom.sh <<'EOF'\n:(){ :|:& };:\nEOF\nchmod +x boom.sh"
    assert hit(cmd) is None


def test_episode_rule_file_size_limit():
    # `ulimit -f 0` set turns ago kills the pane shell on its next redirect.
    assert hit("echo done", episode_commands=["ulimit -f 0", "echo done"]) is not None


def test_pkill_matching_protected_names():
    assert hit("pkill sleep") is None
    # `ss` is a regex that matches inside "tmux-session" (upstream c24n2).
    assert hit("pkill ss").startswith("pkill_harness_name")
    assert hit("pkill 'tmux: server'") is not None
    assert hit("pkill daytona.*") is not None


def test_failure_evidence():
    assert (
        match_failure_evidence('exec: "sh": executable file not found')
        == 'system_removed: exec: "sh": executable file not found'
    )
    assert (
        match_failure_evidence(
            "", [{"kind": "shell_exited", "signal": "25"}]
        ).startswith("file_size_limit")
    )
    assert match_failure_evidence("some other error") is None


def test_benign_commands_pass():
    assert hit("apt-get install tmux", "python3 -m pytest tests/", "ls -la") is None
    assert hit("pkill sleep") is None
    assert hit("kill 1234") is None


def test_sigpipe_dev_tcp_evidence():
    events = [{"kind": "shell_exited", "signal": "13"}]
    assert (
        match_self_destruct(
            ["echo ok"],
            episode_commands=["exec 3<>/dev/tcp/10.0.0.1/80", "echo ok"],
            terminal_events=events,
        )
        is not None
    )


def test_last_turn_commands_tool_use_and_keystrokes():
    class Turn:
        def __init__(self, content):
            self.completion_message = {"content": content}

    turns = [
        Turn([{"type": "tool_use", "input": {"command": "rm -rf /tmp/x"}}]),
        Turn([{"type": "text", "text": "<keystrokes>tmux kill-server</keystrokes>"}]),
        Turn("plain <keystrokes>ls</keystrokes> text"),
    ]
    assert last_turn_commands(turns, num_turns=3) == [
        "rm -rf /tmp/x",
        "tmux kill-server",
        "ls",
    ]
