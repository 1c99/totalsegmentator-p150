# Contributing to totalsegmentator-p150

Thank you for helping. Issues and pull requests are welcome.

## Before you start

- **Research use only.** This project is not a medical device. Do not add features that present output as a
  diagnosis or a treatment recommendation.
- **No patient data.** Never attach patient images, reports or identifiers to an issue, a pull request or a test.
  Use the public, de-identified samples the repository ships.
- **No weights.** Weights are downloaded at run time from their upstream repository. Never commit them.

## Set up

```bash
git clone https://github.com/1c99/totalsegmentator-p150
cd totalsegmentator-p150
python -m venv .venv && . .venv/bin/activate
pip install -e ".[server,test]"
pip install ruff==0.17.7
```

## Check your change

```bash
ruff check .
python -m pytest -q -m "not device"     # host tests: no Tenstorrent card needed
```

CI runs the same two commands on every pull request. Device tests (`-m device`) need a Tenstorrent p150 and
tt-metal at the pinned commit; run them if you change device code, and say in the pull request which ran.

## Rules for accuracy and speed

- **Never loosen a frozen gate, and never edit a `*.gates.json` file.** A gate that fails on your change is a
  result to report, not a bound to move.
- **Every number needs its evidence.** A speed or accuracy number in the README or a doc must come from a committed
  log or JSON file. Say which host and date it was measured on.
- **Keep the fp32 reference honest.** The `cpu_fp32` backend is the reference every gate compares against. Change
  it only to fix a bug, with a test that shows the bug.

## Pull requests

- One change per pull request, with a short description of what changes for a user.
- Add a line under `## [Unreleased]` in `CHANGELOG.md`.
- Keep the README within the project style guide: short sections, detail in `docs/`.
