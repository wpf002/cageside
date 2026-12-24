# Cageside

Counts strikes in single-camera fight footage. It finds both fighters, detects punches and kicks, judges whether each one landed, and writes a strike list and an overlay video.

**Accuracy on real fights is unknown.** The rules and limits have only been tested on synthetic data.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra pose
```

The first run downloads the pose model named in `cageside.toml`.

## Use

```bash
uv run cageside run data/fight.mp4 --start 60 --end 360
```

Results go to `out/<video name>/`:

| File | What it holds |
| --- | --- |
| `strikes.json` | Every strike with fighter, time, type, side, outcome and target, plus totals |
| `overlay.mp4` | The video with skeletons and running totals. No sound |
| `cage-map.png` | Positions from above, when `[cage]` is set |
| `tracks.npz` | The saved pose pass. Redone when the video, window or pose settings change |

Compare totals with official stats typed into a JSON file such as `{"Red": {"thrown": 50, "landed": 20}, "Blue": {"thrown": 41, "landed": 18}}`:

```bash
uv run cageside bench out/fight/strikes.json official.json
```

## Settings

`cageside.toml` in the current folder is loaded automatically. `--config` picks another file. Set each fighter's name and shorts colour, and set `shirt_check = false` if they wear shirts.

## Code

| File in `src/cageside/` | Job |
| --- | --- |
| `extract.py` | Runs the pose model and tracker, saves results to `tracks.npz` |
| `appearance.py` | Colour signatures and the shirt check |
| `identity.py` | Decides which body is which fighter |
| `strikes.py` | Punch, kick, landed and target rules |
| `cagemap.py` | Cage positions |
| `render.py` | Overlay video |
| `bench.py` | Compares totals with typed-in official stats |

`cli.py`, `config.py`, `keypoints.py`, `results.py` and `video.py` support these.

## Known Limits

- Knees, elbows, clinch work and ground strikes have no rules of their own.
- One camera can't see depth, so a strike passing in front of the opponent can count as landed.
- If the tracker swaps the two fighters within one unbroken track, the swap isn't corrected.
- Shirt and skin of nearly the same colour can't be separated by colour. That person is kept unless the two fighters stay closer to each other.
- Cage positions need a camera that doesn't move.

## Checks

```bash
uv run pytest
uv run ruff check .
```

## Licence Note

The pose model comes from Ultralytics, which is AGPL-3.0. A closed commercial product needs their paid licence or a different model.
