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

## Label And Score

Mark every strike in a clip by hand, at the moment of full reach:

```bash
uv run cageside label data/tune/round1.mp4
```

Click the window so it receives keys. Each strike takes four keys, in any order. The first one pauses the video, and the strike is saved at the frame on screen when the fourth is pressed.

| Choice | Keys |
| --- | --- |
| Fighter | `1` `2`, named in `cageside.toml` |
| Type | `P` punch, `K` kick |
| Outcome | `L` landed, `X` blocked, `M` missed |
| Target | `H` head, `B` body, `G` leg |

The panel lists the playback keys. Labels are saved after every change to `round1.labels.json` beside the video, and reopening the clip continues from the last one. Label the whole clip, because an unlabelled strike counts as a false alarm.

```bash
uv run cageside score out/round1/strikes.json data/tune/round1.labels.json
```

A detected strike matches a label from the same fighter within 0.25 seconds, and each label is used once. The report gives precision, recall and F1 for thrown and landed strikes, the error in each fighter's totals, and every mistake with its time.

## Measure A Folder

Run and score every labelled clip in one or more folders, and save the tables:

```bash
uv run cageside measure data/tune data/test --report out/accuracy.md
```

`--report` replaces the file. Leave it off to only print the tables. Results for each clip go to `out/<folder>/<clip>/`.

Fighters differ from clip to clip, so put a config beside each video with the same name, such as `data/tune/round1.toml`. Pass it with `--config` when labelling that clip.

## Settings

`cageside.toml` in the current folder is loaded automatically. `--config` picks another file. Set each fighter's name and shorts colour, and set `shirt_check = false` if they wear shirts. For boxing, set `boxing = true` under `[strikes]` to ignore kicks and strikes to the legs.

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
| `labeller.py`, `label_window.py` | Labelling keys and window |
| `labels.py` | The label file |
| `score.py` | Checks each strike against the labels |
| `measure.py` | Runs and scores folders of clips |

`cli.py`, `config.py`, `files.py`, `keypoints.py`, `pipeline.py`, `results.py` and `video.py` support these.

## Known Limits

- Punch counts are below the accuracy target. Scores and the stop decision are in [docs/accuracy.md](docs/accuracy.md).
- Knees, elbows, clinch work and ground strikes have no rules of their own.
- One camera can't see depth, so a strike passing in front of the opponent can count as landed.
- If the tracker swaps the two fighters within one track, the swap is found from their colours. Swaps
  shorter than a second, or between fighters dressed alike, aren't corrected. Gloves held over a
  shirt can cause a brief wrong name.
- Shirt and skin of nearly the same colour can't be separated by colour. That person is kept unless the two fighters stay closer to each other.
- Cage positions need a camera that doesn't move.

## Checks

```bash
uv run pytest
uv run ruff check .
```

## Licence Note

The pose model comes from Ultralytics, which is AGPL-3.0. A closed commercial product needs their paid licence or a different model.
