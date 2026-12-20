# TwinTeleop — Physical AI Competition write-up

Team TwinTeleop (Toni Adreal), Nebius × Positronic Physical AI Competition.
Final entry: submission `301ac5b971180ffc` (M8.1), filed 2026-12-13, Total
≈ 0.0163 on `competition.sim_stage_2_v5`. We did not reach the finale; this
write-up records what the policy does, how it got there through five errored
submissions, and the negative result that closed the season. The full
milestone log with per-submission evidence is in [README.md](README.md).

## What the policy is

A scripted Cartesian pick policy — no learned model. The server speaks the
Positronic policy API (protocol v3) on port 8000 and runs a small state
machine per episode session:

1. **Approach**: hold the episode start pose briefly.
2. **Descend**: step down 0.01 m per call to a fixed floor
   (`start_z − 0.25 m`), keeping the start x/y and orientation; every target
   is clamped to a box around the start pose and each call moves at most
   0.02 m.
3. **Close**: gripper to 0.90 (the lab-task gripper fully closes near 0.90,
   not 1.0).
4. **Verify**: read the measured grip back. A reading below 0.85 means the
   fingers closed on something; at or above it, the grasp missed.
5. **Search (M7)**: on a miss, retry the pick at grasp-verified offsets —
   centre, ±0.06 m in x, ±0.06 m in y, centre again — inside a 300-call
   budget, then lift and hold.

The declared client stack is part of the method, because the platform runs
it in its harness: `chunked_schedule` v2 (fps 20) outermost, then a parallel
pair — `absolute_position_action` v1 with explicit
`tgt_ee_pose_key="robot_command.pose"` and `tgt_grip_key="target_grip"`, and
`select_observation_fields` identity-mapping only the three fields the
policy reads (`robot_state.ee_pose`, `robot_state.status`, `grip`) — then
`change_ee_frame` v2 stating the gripper frame. The server answers a
one-element chunk, `[{"action": <8-vector>}]`. The observation is small on
purpose: the 15 s/call limit starts before the observation is sent, so
fewer fields also means faster calls. The server keeps no cross-copy state,
because the platform may run the image in several copies.

M8.1 adds one perception step in front of the blind tour. A probe moves the
end effector +0.03 m in x, then y, and tracks the wrist-camera blob centroid
to measure the pixel-per-metre Jacobian — no camera calibration or sign
convention is assumed. If the Jacobian is well conditioned, the policy
servos the blob under the gripper and tries that point first; the full M7
tour still runs after it, unchanged. Detection is colour-agnostic
(border-median background, bottom strip excluded for the gripper fingers).
Any failure — no blob, degenerate Jacobian, exception — turns vision off
and the policy is exactly M7.

## How we got a scored submission: five wire faults

Our first five submissions errored before scoring. Each fault was in the
declared stack or the answer shape, not the pick logic, and each fix is a
lesson another team can reuse:

- **M2 → M3**: the platform client builds declared codecs with
  `Codec.from_spec_args(**args)`; relying on codec defaults that exist in
  the newest client breaks on the platform's older one. Declare every
  argument explicitly. The lightweight model server also does not copy
  stack frame metadata into the handshake, so the server must state
  `ee_frames` itself.
- **M3 → M4**: the client compares handshake `ee_frames` against the
  stack's, per key, including the identity offset. Hand-writing
  `{"site": "gripper"}` differs from the stack's serialised frame. Derive
  the metadata from the same declaration as the stack component. Separately,
  an action codec selects no observation fields; without a parallel
  observation codec the client sends the server nothing.
- **M4 → M5**: `SelectObservationFields.encode` is a plain dict lookup, so
  selecting a conditional field raises `KeyError` wherever the client does
  not send it. `robot_state.ee_wrench` is absent on arms that measure no
  wrench (the MolmoSpaces lab simulator). Select only unconditional fields;
  we replaced the wrench contact stop with a fixed-depth descent.
- **M5 → M6**: the scheduler takes the infer answer as the chunk and plays
  each element as one waypoint's commands. Answering a bare dict makes the
  waypoint's commands the string `"action"`, and `dict.update("action")`
  raises `ValueError`. Answer a chunk (a list), and place the parallel
  codec after `chunked_schedule` so it wraps the infer call and decodes the
  answer into typed commands before playback.
- **M6** was our first scored submission (Total 0.016). The fix was verified
  before filing by building the declared stack from its serialized form and
  driving it end-to-end through `ExecutionRuntime` — that check is now
  check 15 in `test_pick.py`, and it reproduces the exact path that errored
  M5.

## Results, including the negative one

Per-eval scores from the platform status API (Total is the mean of the
MolmoSpaces and RoboLab scores; lab evals are part of each):

| Submission | Policy | molmo.stage_2 | molmo.lab_v5 | robolab.stage_2 | robolab.lab_v5 | Total |
|---|---|---|---|---|---|---|
| `54f5fc391b74e563` (M6) | blind pick, fixed depth | — | — | — | — | 0.016 |
| `74865c0b939777c3` (M7) | + grasp-verified offset search | 0.02 | 0.0 | 0.0483 | 0.0 | ≈0.0163 |
| `6067a507838d0bf2` (M8) | + servo, tour around servo point | 0.02 | 0.0 | 0.0383 | 0.0 | ≈0.0139 |
| `301ac5b971180ffc` (M8.1) | servo attempt prepended to M7 tour | 0.02 | 0.0 | 0.0483333 | 0.0 | ≈0.0163 |

Three honest readings:

1. **The offset search did not move the board.** M7 tied M6 exactly. On this
   episode set, the objects the blind pick can reach are already reached
   from the centre; the ±0.06 m tour added attempts, not successes.
2. **Blob servoing, structured wrong, loses points.** M8 centred its tour
   on the servo point; when the servo point is wrong, previously reachable
   objects fall outside the tour, and robolab.stage_2 dropped from 0.0483
   to 0.0383. M8.1 prepends the servo attempt instead of recentring the
   tour, which restored the lost points but added none: vision either
   stayed off or its attempts matched the tour's. Colour-blob centring is
   not object-level perception; standard-task gains need task-conditioned
   detection, and lab tasks need a place phase we never built (lab scores
   stayed 0 from M6 to M8.1).
3. **Local tests verify logic, not the robot.** `test_pick.py` drives a
   perfectly tracking simulated arm plus a synthetic wrist camera. It
   caught every wire fault above before filing, but a green local run says
   nothing about simulator dynamics — the board scores above are the only
   real measurement.

## Reproduce it

The code that builds the submitted image is this repository at commit
`a02a954` (M8.1); later commits add documentation, this write-up and the
licence only — `server.py`, `Dockerfile` and `requirements.txt` are
unchanged since `a02a954`.

```bash
docker build -t phail-policy .
docker run --rm -p 8000:8000 phail-policy   # serves the policy API, no arguments
```

Local verification without Docker:

```bash
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python test_pick.py   # expect: M8.1 PICK TEST PASSED
```

`test_pick.py` covers the handshake and declared stack, the pick phases,
the grasp-verified search, the serialized-declaration end-to-end path, and
the vision checks (probe Jacobian servo, clutter fallback, decoy fallback).
Scoring runs through the platform: `positronic eval run --eval
competition.sim_stage_2_v5` with the image pinned by digest, as in
`.github/workflows/phail-eval.yml`.

## What we would do next

Task-conditioned object detection from the wrist and shoulder cameras
instead of a colour blob, a place phase for lab tasks, and a learned
residual on top of the scripted descent — in that order. The scripted
skeleton, the wire-fault checks and the fallback-first structure are the
parts worth keeping.

Licence: MIT (see [LICENSE](LICENSE)).
