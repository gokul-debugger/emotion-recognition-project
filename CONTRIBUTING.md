# Contributing

Thanks for looking at this project. Small, focused changes are easiest to review.

## Set up

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,dashboard]"
.venv/bin/ruff check .
.venv/bin/pytest
```

The tests use fakes and run without model weights or a camera. One test that exercises the real models skips itself
unless the EmotiEffLib weights are cached in `~/.emotiefflib`. The YuNet detector file is needed only to run the app, not the tests.

## Ground rules

- Open an issue first for anything large, so effort is not wasted.
- Keep `ruff check .` and `pytest` green. Add or update tests for behaviour changes.
- Do not commit model weights, datasets (RAF-DB and similar are licensed separately), camera footage, photos of real people,
  private paths, or third-party artwork such as GIFs. The `overlays/` folder is Git-ignored for that reason.
- Say plainly what was and was not tested. Anything not tried on real footage should be described that way.
- Do not present results as clinical validation or as more than they are.

## Pull requests

Branch from `main`, give the branch a `feature/` prefix, and describe what changed and why. CI must pass before merging.
