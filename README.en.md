# PianoMotion Posture

**An initial extension of first-generation midi-to-PianoMotion for shoulder, elbow, and torso motion during cross-body reaches in Blender.**

[简体中文](README.md) · [Project origins](#project-origins) · [Quick start](#quick-start) · [Generate an animation](#generate-an-animation) · [Validation and limitations](#validation-and-limitations)

## Project origins

This project builds on document97's open-source **midi-to-PianoMotion**, an unofficial recreation of the piano performance feature in BSide: Olivia Lin. The upstream project reads MIDI, assigns notes to hands and fingers, and generates piano performance animations for MMD characters in Blender. It is licensed under GNU AGPL v3. [Upstream GitHub repository](https://github.com/document97/midi-to-PianoMotion)

**The development baseline is the first-generation solver**, specifically upstream commit `d137860` from October 20, 2026. The upstream README identifies `fp64` as the preserved first-generation branch and `fp32-numba` as the second generation and current default. In this repository, **v7** denotes a local iteration of the posture solver. The instructions below use the pinned commit. [Pinned baseline commit](https://github.com/document97/midi-to-PianoMotion/commit/d13786027f7871eab8771f68fe161d8bfa731546) · [Upstream branch notes](https://github.com/document97/midi-to-PianoMotion#readme)

This extension started with a specific motion problem. When the right hand reaches a low key, its elbow can clip through the torso while the other hand falls short of its own target. This prototype uses the upstream fingering and initial motion, then recomputes the crossing arm's route, distributes rotation across the spine, and checks the space available to both arms before writing the animation to Blender. The solver runs locally on the CPU.

```mermaid
flowchart LR
    A["Upstream fingering and motion"] --> C["Cross-body detection, arm IK, and trajectory selection"]
    B["Character calibration"] --> C
    C --> D["Pose curves and per-frame errors"]
    D --> E["Apply to a Blender performance copy"]
```

## How it works

- **Identify the crossing hand.** Compare the pressed keys with the shoulder positions. Candidate ranking protects the crossing hand's contact and arm route first, then considers the other hand's reach. Note, hand, and finger assignments come from the upstream plan.
- **Solve the arms and torso together.** Infer elbow candidates from wrist targets and evaluate them against key height, wrist angles, and clearance around the torso and both arms. Distribute torso rotation over three spine segments and apply forward lean in the rotated body's frame.
- **Select a continuous trajectory.** Compare torso angles, upper-arm direction, and wrist position between frames when choosing among candidates. Record fingertip contact error and fallback wrist displacement separately.

## Quick start

Run these commands from the repository root. The solver was checked with Python 3.12, NumPy, and SciPy. The five synthetic tests require only the Python dependencies.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python solve_posture.py --help
```

## Generate an animation

This workflow uses your own scene and character assets and was checked with Blender 5.2. If `blender` is absent from your shell's path, use the executable's full path.

1. **Prepare one upstream performance.** Use the pinned first-generation commit `d137860` to generate the corresponding `plan.json`, `motion.npz`, and `performer.blend` with its keyboard, pedal, and preview audio. Place them under `song/` for the commands below. Upstream uses `pianist/performer/rig_export.py` to export the rig and `pianist/performer/blender_main.py` to generate the performance. [Upstream scene setup and commands at d137860](https://github.com/document97/midi-to-PianoMotion/blob/d13786027f7871eab8771f68fe161d8bfa731546/README.en.md)
2. **Export the character calibration.** Start with the same character's upstream neutral-seated `rig.json` and `hand_calibration.json`. Copy the template to `mapping.json` and fill in the object, bone, and vertex group names. Order the three spine bones from pelvis to chest. Run the exporter on the matching neutral-seated scene with a fresh output directory. Then place the character's own `hand_calibration.json` in that directory. [Rig mapping template](examples/rig-mapping.json)

   ```bash
   blender -b seated-neutral.blend --python-exit-code 1 -P integrations/export_calibration.py -- --map mapping.json --rig upstream-rig.json --output calibration
   ```

3. **Solve and apply the posture.** Replace `CharacterArmature` with the armature object's name in the animated scene. Use fresh filenames for the outputs.

   ```bash
   python solve_posture.py --rig-dir calibration --plan song/plan.json --motion song/motion.npz --output result/posture.npz
   blender -b song/performer.blend --python-exit-code 1 -P integrations/apply_blender.py -- --armature "CharacterArmature" --rig calibration/rig.json --posture result/posture.npz --output result/performance.blend
   ```

| Input or output | Contents |
| --- | --- |
| `plan.json` | MIDI pitch, hand and finger, contact time, and physical release time for each note. |
| `motion.npz` | Sample times, key-depth curves, both wrist trajectories, and finger joint parameters. |
| `calibration/` | `rig.json`, `spine_skin.npz`, `collision_source.npz`, and your `hand_calibration.json`. |
| `posture.npz` | Spine, shoulder, arm, and finger pose curves, plus `pad_error_mm` and `wrist_correction_mm` by frame and hand. |
| `performance.blend` | Performance copy with the new pose curves and the base scene's animated keys, pedal, and audio. |

Use metres with +X toward the treble, +Y toward the keys, and +Z up. The motion and base animation must share the same clip and start time, with time zero on Blender frame 1. The solver samples at 24 Hz and the writer converts to the scene frame rate. Output uses a same-volume rename on Windows and requires hard-link support in the output directory on other platforms.

## Validation and limitations

This is the v7 research prototype. The following case study compares individual frames from a development performance of *Lightning Moment*.

| Frame | Observation |
| --- | --- |
| 3637 | Intersecting right-sleeve/torso triangle pairs fell from 18 in v6 to 0 in v7. The largest fingertip contact error across both hands was still about 38.6 mm in v7. |
| 1727 | The non-crossing left little finger missed by about 156 mm. Protecting the crossing hand can leave the other hand short of its target. |

Extreme chords can trigger a fallback wrist adjustment, and torso rotation can still jump between frames. Bring your own scene and music assets. Results depend on the rig, calibration, and performance.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`solve_posture.py`](solve_posture.py) | Command-line entry point for turning the calibrated performance into pose curves. |
| [`posture/`](posture/) | Cross-body classification, hand contacts, arm and spine IK, and trajectory selection. |
| [`integrations/`](integrations/) | Blender calibration export and animation curve writing. |
| [`vendor/`](vendor/) | Required upstream kinematics, contact geometry, and curve helpers. |
| [`tests/`](tests/) | Five asset-free tests for crossing, candidate ranking, elbow depth, contact projection, and continuity. |

## Credits and license

Thanks to document97 for open-sourcing the original solver. This repository includes upstream kinematics, contact geometry, and curve-writing code, with attribution and changes documented by file. The source is distributed under GNU AGPL v3. [Third-party notices](THIRD_PARTY.md) · [License](LICENSE)
