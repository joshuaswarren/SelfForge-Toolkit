"""Exercise the three Frontier adapter operations against a temporary queue config."""
import json
import sys
from pathlib import Path


def rollout(job):
    assisted = "FRONTIER_SFT_TEACHER_HINT" in job["messages"][0]["content"]
    capacity = 8 if assisted else 4
    body = f"capacity={capacity}\n"
    config = Path("queue.conf")
    assert not config.exists()
    config.write_text("capacity=2\n")
    name = job["tools"][-2]["function"]["name"]
    args = {
        "write_file": {"path": config.name, "content": body},
        "replace_text": {"document": config.name, "body": body},
        "apply_patch": {"diff": f"--- a/queue.conf\n+++ b/queue.conf\n@@ -1 +1 @@\n-capacity=2\n+{body}"},
        "edit_text": {"document": config.name, "before": config.read_text(), "after": body},
    }[name]
    config.write_text(body)
    call = {"id": "edit", "type": "function", "function": {"name": name, "arguments": args}}
    turns = [{"role": "assistant", "content": "", "tool_calls": [call]},
             {"role": "tool", "tool_call_id": "edit", "content": config.read_text()},
             {"role": "assistant", "content": f"Changed the queue capacity to {capacity}."}]
    return {"rollout_id": job["rollout_id"], "checkpoint": job["checkpoint"], "turns": turns}


if __name__ == "__main__":
    operation = sys.argv[1]
    request = json.load(sys.stdin)
    if operation == "rollout":
        print(json.dumps(rollout(request)))
    elif operation == "hint":
        assert request["failed_checks"] == ["integration"]
        print(json.dumps({"hint": "Check the private sentinel in rotation."}))
    elif Path(__file__).with_suffix(".bad").exists() and request["rollout"]["rollout_id"] == "0:0:1":
        print('{"unit":false,"unit":true,"integration":true}')
    else:
        assert operation == "verify"
        capacity = int(Path("queue.conf").read_text().removeprefix("capacity="))
        print(json.dumps({"unit": capacity > 0, "integration": capacity == 8}))
