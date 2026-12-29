"""Exercise the live summary API without modifying incident workflow/history."""
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"


def get(path, method="GET"):
    request = Request(BASE + path, method=method)
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def main():
    events = get("/events?limit=100")
    event = next((item for item in events if item.get("evidence_path")), None)
    if event is None:
        raise RuntimeError("No incident snapshot available; no synthetic incident was inserted")
    path = "/events/" + event["event_id"] + "/local-summary"
    started = time.monotonic()
    result = get(path + "?background=true", "POST")
    initial_seconds = time.monotonic() - started
    health_started = time.monotonic()
    health = get("/health/cameras")
    health_seconds = time.monotonic() - health_started
    deadline = time.monotonic() + 110
    while result.get("status") == "pending" and time.monotonic() < deadline:
        time.sleep(.25)
        result = get(path)
    after = get("/events/" + event["event_id"])
    report = {
        "event_id":event["event_id"], "post_seconds":round(initial_seconds,3),
        "health_seconds":round(health_seconds,3), "result":result,
        "checks": [
            {"check":"nonblocking summary request", "passed":initial_seconds < 2},
            {"check":"health remains responsive", "passed":health_seconds < 2 and bool(health)},
            {"check":"summary completes or explains fallback", "passed":result.get("status") in ("ready","fallback") and bool(result.get("summary"))},
            {"check":"summary is not an alarm authority", "passed":result.get("alarm_authority") is False},
            {"check":"event workflow retained", "passed":all(after.get(key)==event.get(key) for key in ("status","severity","operator_note"))},
        ],
        "real_vision_narration":"verified" if result.get("status")=="ready" and not result.get("fallback") else "not_verified",
    }
    (ROOT/"outputs/summary_runtime_validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return 0 if all(check["passed"] for check in report["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
