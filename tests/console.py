"""Run a finite set of real, single-environment RoboDojo console tests (GPU)."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--out", type=Path, default=Path("runs/console.json"))
    args = parser.parse_args()

    def api(endpoint, data=None):
        payload = json.dumps(data).encode() if data is not None else None
        headers = {"Content-Type": "application/json", "X-Eval-Console": "1"}
        with urlopen(
            Request(f"{args.url}/api/{endpoint}", payload, headers), timeout=15
        ) as resp:
            return json.load(resp)

    records = json.loads(args.out.read_text()) if args.out.exists() else {}
    allowed = api("catalog")["benchmarks"]["RoboDojo"]["tasks"]["deposit_coin"]
    for key in args.policies:
        assert key.startswith("sgr") and key in allowed, key
        if key in records:
            assert records[key]["episodes"] == args.episodes
            job = records[key]
        else:
            cfg = dict(
                benchmark="RoboDojo",
                task="deposit_coin",
                suite="arx_x5",
                policy=key,
                seed=0,
                episodes=args.episodes,
            )
            job = api("jobs", cfg)
            records[key] = job
            args.out.write_text(json.dumps(records, indent=2) + "\n")
        print(key, f"{args.url}/#{job['id']}", flush=True)
        while (job := api("jobs/" + job["id"]))["state"] == "running":
            time.sleep(5)
        if job["state"] != "completed":
            raise RuntimeError(job)
        assert job["weights"]["intervention"] == (
            "shallow" if "miss" in key else "none"
        )
        expected_mode = (
            "refresh"
            if key.endswith("refresh")
            else "open"
            if key.endswith("open")
            else "probe"
            if "probe" in key
            else "world"
        )
        assert job["weights"]["decision"] == expected_mode
        assert (job["weights"].get("baseSeed") == 0) == ("fastwam" in key)
        assert len(job["results"]) == args.episodes
        for ep in range(1, args.episodes + 1):
            with urlopen(
                Request(
                    f"{args.url}/api/jobs/{job['id']}/{ep}.mp4",
                    headers={"Range": "bytes=0-31"},
                )
            ) as resp:
                assert resp.status == 206 and b"ftyp" in resp.read()
            events = [r for r in job["decisions"] if r["episode"] == ep]
            assert events or "fastwam" in key
            assert [r["attempt"] for r in events] == list(range(1, len(events) + 1))
            assert len(events) <= (1 if key.endswith(("open", "refresh")) else 2)
            if expected_mode == "probe":
                for i, event in enumerate(events):
                    expected = "carry" if event["carry"] >= 0.5 else "retry" if i == 0 else "hold"
                    assert event["decision"] == expected
            if expected_mode == "refresh" and events:
                e = events[0]
                if e["carry"] < 0.5:
                    assert (
                        e["decision"] == "refresh" and e["discarded"] == -e["step"] % 24
                    )
                else:
                    assert e["decision"] == "carry"
            print(ep, events, job["results"][ep - 1], flush=True)
        records[key] = {
            k: job[k]
            for k in (
                "id",
                "policy",
                "seed",
                "episodes",
                "state",
                "results",
                "decisions",
            )
        }
        args.out.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
