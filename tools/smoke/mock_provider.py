"""Synthetic OpenAI-compatible endpoint for the isolated smoke-test network."""

import json
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

MARKER = "[smoke] respond"
MANIFEST_MARKER = "[smoke] manifest"
REPLY = "[smoke] acknowledged"
MANIFEST_REPLY = "[smoke] manifest acknowledged"
MAX_OBSERVATIONS = 100


class SmokeServer(ThreadingHTTPServer):
    def __init__(self, address):
        super().__init__(address, SmokeHandler)
        self.observations = deque(maxlen=MAX_OBSERVATIONS)
        self.lock = Lock()


class SmokeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def respond(self, status, value):
        body = json.dumps(value, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"ok": True})
        elif self.path == "/observations":
            with self.server.lock:
                observations = list(self.server.observations)
            self.respond(200, observations)
        else:
            self.respond(404, {"error": "unknown endpoint"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.respond(404, {"error": "unknown endpoint"})
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 1024 * 1024:
                raise ValueError("invalid request size")
            request = json.loads(self.rfile.read(length))
            messages = request["messages"]
            if not isinstance(messages, list) or not messages or messages[-1]["role"] != "user":
                raise ValueError("latest message must be a user observation")
            observation = json.loads(messages[-1]["content"])
            if not isinstance(observation, dict) or not isinstance(observation["events"], list):
                raise TypeError("observation must include events")
            if not isinstance(observation["action_results"], list):
                raise TypeError("observation must include action results")
            model = request["model"]
            if not isinstance(model, str) or not model:
                raise ValueError("model is required")
            events = observation["events"]
            if any(not isinstance(event, dict) for event in events):
                raise ValueError("events must be objects")
        except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
            self.respond(400, {"error": f"invalid smoke request: {type(exc).__name__}"})
            return

        with self.server.lock:
            self.server.observations.append(observation)
        requested = any(
            event.get("type") == "radio"
            and isinstance(event.get("text"), str)
            and event["text"].endswith(f">{MARKER}</crew_radio>")
            for event in events
        )
        manifest_requested = any(
            event.get("type") == "radio"
            and isinstance(event.get("text"), str)
            and event["text"].endswith(f">{MANIFEST_MARKER}</crew_radio>")
            for event in events
        )
        manifest_returned = any(
            result.get("type") == "crew_manifest"
            and result.get("ok") is True
            and isinstance(result.get("crew_manifest"), dict)
            and isinstance(result["crew_manifest"].get("crew"), list)
            and all(
                isinstance(member, dict)
                and isinstance(member.get("name"), str)
                and isinstance(member.get("job"), str)
                for member in result["crew_manifest"]["crew"]
            )
            for result in observation["action_results"]
            if isinstance(result, dict)
        )
        message = {"role": "assistant", "content": None}
        if manifest_requested:
            message["tool_calls"] = [{
                "id": "call_manifest_smoke",
                "type": "function",
                "function": {
                    "name": "crew_manifest",
                    "arguments": json.dumps({"type": "crew_manifest"}),
                },
            }]
        elif requested or manifest_returned:
            reply = MANIFEST_REPLY if manifest_returned else REPLY
            message["tool_calls"] = [{
                "id": "call_smoke",
                "type": "function",
                "function": {
                    "name": "say_radio",
                    "arguments": json.dumps({
                        "type": "say_radio", "channel": "Common", "message": reply
                    }),
                },
            }]
        self.respond(200, {
            "id": "chatcmpl-smoke",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if requested else "stop",
            }],
        })


if __name__ == "__main__":
    SmokeServer(("0.0.0.0", 8080)).serve_forever()
