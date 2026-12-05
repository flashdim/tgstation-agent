"""Exercise the real agent over HTTP using synthetic game payloads."""

import json
import uuid
from urllib.request import Request, urlopen

AGENT = "http://tgstation-agent:8000"
MOCK = "http://mock-provider:8080"
TOKEN = "smoke-test-token"


def post(path, payload):
    request = Request(
        AGENT + path,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    round_id = "smoke-" + uuid.uuid4().hex
    tick = {
        "version": 1,
        "tick_id": 1,
        "round_id": round_id,
        "laws": [{"kind": "inherent", "text": "Assist crew."}],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 1},
        "events": [{
            "type": "radio", "time": 1, "source": "Test crew", "channel": "Common",
            "text": "[smoke] respond",
        }],
    }
    require(post("/reset", {"version": 1, "round_id": round_id}) == {"ok": True}, "reset failed")
    response = post("/tick", tick)
    require(response == {
        "version": 1, "tick_id": 1, "actions": [{
            "type": "say_radio", "channel": "Common", "message": "[smoke] acknowledged"
        }],
    }, "unexpected radio response")
    for tick_id, reason in enumerate(("invalid_channel", "network_unavailable"), start=2):
        response = post("/tick", {
            **tick, "tick_id": tick_id, "events": [],
            "action_results": [{
                "action_index": 0, "type": "say_radio", "ok": False, "reason": reason,
            }],
        })
        require(response == {"version": 1, "tick_id": tick_id, "actions": []}, "tick failed")
    with urlopen(MOCK + "/observations", timeout=10) as response:
        observations = [item for item in json.load(response) if item["round_id"] == round_id]
    require(len(observations) == 3, "provider did not receive all three observations")
    require(
        observations[0]["events"][0]["text"].endswith(">[smoke] respond</crew_radio>"),
        "provider did not receive synthetic radio",
    )
    require(
        [item["action_results"][0]["reason"] for item in observations[1:]]
        == ["invalid_channel", "network_unavailable"],
        "provider did not receive action results",
    )
    print("Agent and mock-provider HTTP smoke passed; TG was not exercised.")


if __name__ == "__main__":
    main()
