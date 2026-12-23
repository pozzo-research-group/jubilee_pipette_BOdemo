# jubilee_pipette_BOdemo: session guide

Read this first in every session, and update it when the status changes. Status as of 2026-12-22, from the repository itself.

## What this is

Autonomous colour matching on Science Jubilee: an OT-2 pipette mixes paint, a camera reads the colour, Bayesian optimization picks the next mix. Used for demos and teaching.

## Objectives

A working demonstration of a self-driving experiment. Next steps are not written down in this repository. **Ask Lilo Pozzo or the maintainer before starting new work.**

## Status

- Last change on `main`: 2024-08-05.
- Branch `wip-fix-dependencies` (2025-10-08) is **not merged**. It has no code fixes, only notes in the README on what fails: `colormath` and `pymixbox` are missing from the dependencies, and the Ax and numpy versions conflict.
- It replaces the archived `colormixdemo`.

## Where things are

| File | Contents |
|---|---|
| `RobRoss_Happy_Little_Accidents.ipynb` | The experiment on a robot |
| `in_silico_colormix.ipynb` | The same without a robot |
| `src/jubilee_pipette_bodemo/` | `color_matcher.py` runs it, `Jubilee_protocols.py` moves the robot, `image_processing.py` reads colour |
| `streamlit_dash/` | Live results |

## Working here

`pip install -e .` Install [science-jubilee](https://github.com/machineagency/science-jubilee) in the same environment. The default optimizer runs in [bo-serving](https://github.com/pozzo-research-group/bo-serving). **Start with the simulation:** `in_silico_mixing=True`.

## Known gaps

- **Installation is known to fail with current packages** (see the branch above). Fixing it is the obvious next step.
- The tests are only the generated template.
- The optimizer is fixed in the `ColorMatcher` constructor and must be changed in code.

## Rules

- **Never move a real robot without a clear go-ahead for that run.** Test in simulation first. The person at the machine starts it, with a hand near the emergency stop.
- Never invent offsets, calibration values or concentrations. They are measured at the machine.
- Changes go through a branch and a pull request. The maintainer decides what is merged.
- Follow the group's [repository guide](https://github.com/pozzo-research-group/.github/blob/main/REPOSITORY_GUIDE.md). No passwords, raw data or large files.
