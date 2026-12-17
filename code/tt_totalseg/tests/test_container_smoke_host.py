"""code/scripts/container_smoke.sh against stand-in `docker` and `tt-model` commands that record their calls: usage
errors, a container that already exists under the package's name is left alone, and a container the script served
is always stopped with its log and result record kept."""

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "container_smoke.sh"


def fake(bin_dir: Path, name: str, body: str) -> None:
    p = bin_dir / name
    p.write_text(f"#!/usr/bin/env bash\necho \"{name} $*\" >> \"$CALLS\"\n{body}\n")
    p.chmod(0o755)


def run(tmp_path: Path, *args: str, container_exists: bool = False, serve_rc: int = 1, manifest: bool = True):
    staged, bin_dir, calls, logs = tmp_path / "pkg", tmp_path / "bin", tmp_path / "calls.log", tmp_path / "logs"
    staged.mkdir(exist_ok=True)
    bin_dir.mkdir(exist_ok=True)
    if manifest:
        (staged / "tt_kernel_manifest.json").write_text(json.dumps(
            {"name": "totalsegmentator-p150", "container": {"default_profile": "fast",
                                                    "serve_profiles": [{"name": "fast"}, {"name": "accurate"}]}}))
    calls.write_text("")
    fake(bin_dir, "docker", f'[ "$1" = inspect ] && exit {0 if container_exists else 1}\nexit 0')
    fake(bin_dir, "tt-model", f'[ "$1" = serve ] && exit {serve_rc}\nexit 0')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(calls)}
    r = subprocess.run(["bash", str(SCRIPT), *(args or (str(staged), "29999")), "--log-dir", str(logs)], env=env,
                       capture_output=True, text=True, timeout=60)
    return r.returncode, calls.read_text().splitlines(), logs


def test_usage_errors_exit_2_without_touching_anything(tmp_path):
    assert run(tmp_path, "a", "b", "c")[:2] == (2, [])
    assert run(tmp_path, "--bogus")[:2] == (2, [])
    (tmp_path / "empty").mkdir()
    assert run(tmp_path / "empty", manifest=False)[:2] == (2, [])


def test_a_container_already_running_under_the_name_is_left_alone(tmp_path):
    rc, calls, _ = run(tmp_path, container_exists=True)
    assert rc == 1
    assert not [c for c in calls if c.startswith(("tt-model", "docker logs", "docker stop"))], calls


def test_a_container_it_served_is_stopped_and_the_run_is_recorded(tmp_path):
    rc, calls, logs = run(tmp_path, str(tmp_path / "pkg"), "29999", "--profile", "accurate")
    assert rc == 1
    assert "tt-model serve --port 29999 --profile accurate " + str(tmp_path / "pkg" / "tt_kernel_manifest.json") in calls
    assert any(c.startswith("tt-model stop --profile accurate") for c in calls)
    (result,) = logs.glob("totalsegmentator-p150-accurate-*.result.json")
    record = json.loads(result.read_text())
    assert (record["profile"], record["port"], record["rc"], record["result"]) == ("accurate", 29999, 1, "FAIL")
    assert record["container"] == "tt-model-totalsegmentator-p150-accurate"
    assert list(logs.glob("totalsegmentator-p150-accurate-*.container.log"))


def test_without_profile_the_default_profile_names_the_container(tmp_path):
    rc, calls, logs = run(tmp_path)
    assert rc == 1 and any(c.startswith("tt-model stop") for c in calls)
    (result,) = logs.glob("totalsegmentator-p150-fast-*.result.json")
    assert json.loads(result.read_text())["container"] == "tt-model-totalsegmentator-p150-fast"
