# TwinTeleop PhAIL policy server

Scripted policy server for the Nebius x Positronic Physical AI Competition
(PhAIL), team TwinTeleop. Deadline: **2026-12-13 23:59 UTC / 2026-12-14 07:59
Beijing**. Submissions: 5/day. Stage-2 board set is `competition.sim_stage_2_v5`.

Open-source write-up prize entry: see [WRITEUP.md](WRITEUP.md). Licence: MIT
(see [LICENSE](LICENSE)). Final entry: submission `301ac5b971180ffc` (M8.1),
Total ≈ 0.0163.

## M1 — hold-policy scaffold (done 2026-12-07, verified 2026-12-08 r46, superseded by M2)

`server.py` spoke the Positronic policy API (protocol v3) on port 8000. The
policy echoed the measured joints + gripper as its target, so the arm held
still. It scored ~0 by design; M1 proved the pipe.

**Verified 2026-12-08 (r46):** the project `.venv` had NO packages installed
before this round (`pip list` empty), so the earlier "M1 done" claim was
unverified until this run. Installed requirements via
`.venv/bin/python -m pip install -r requirements.txt`
(positronic-model-server 0.3.5, positronic-wire 0.12.2, websockets 17.4,
numpy 2.5.5, pillow) and re-ran `test_wire.py` → `M1 WIRE TEST PASSED`,
exit 0 (protocol-v3 handshake, hold echo, live-measurement follow, two
parallel sessions). Note: pip reported a scipy/numpy conflict with the
system scipy (1.11.4 wants numpy<1.28, venv has 2.5.5) — harmless for the
wire test; scipy is unused by the server.

M1 retired 2026-12-09 (r47): `server.py` replaced by the M2 pick policy and
`test_wire.py` removed; the verification record above and the r46 round log
are the surviving evidence.

## M2 — scripted Cartesian pick policy (done 2026-12-09, r47)

Blind Cartesian pick from the episode start pose: APPROACH (hold ~1 s) →
DESCEND (0.01 m/call, stop on wrench-force contact > 10 N or the floor at
start_z − 0.25 m) → CLOSE (grip 0.90, 10 calls) → LIFT (0.01 m/call to
start_z + 0.05 m) → HOLD. Start-pose x/y/quaternion kept throughout; every
target clamped to a box around the start pose (|dx|, |dy| ≤ 0.10 m,
z ∈ [start_z − 0.30, start_z + 0.20]); per-call step ≤ 0.02 m; faulted arm
(status 3) holds; a missing `ee_pose` fails loudly instead of commanding a
wild target. No perception: it scores only when the task object sits under
the start pose — stated honestly, not as a VLA.

Stack (re-pinned from the official Positronic sources read as text this
round — `docs/connect-your-model.md`, `positronic/policy/codecs/README.md`,
`positronic/policy/codecs/{action,base}.py` on GitHub main):
`change_ee_frame` v2 (site `gripper`, identity — states `ee_frames`) +
`absolute_position_action` v1 (defaults: `tgt_ee_pose_key` =
`robot_command.pose`, `tgt_grip_key` = `target_grip`, `rotation_rep` = quat;
8-D `action` = [x, y, z, qw, qx, qy, qz, grip] → `CartesianPosition` + grip;
codec base `WIRE_VERSION` is 1) + `chunked_schedule` v2 (fps=20).

**Verified 2026-12-09 (r47):** `test_pick.py` → `M2 PICK TEST PASSED`,
exit 0, in the project `.venv` (positronic-model-server 0.3.5) AND re-run
from an isolated copy of `server.py` + `test_pick.py` (exit 0). Checks:
handshake + stack, approach hold, 0.01 m/call descend, contact stop,
grip 0.90 close, lift to start_z + 0.05, floor stop, fault hold, 8-D finite
actions with served_ms < 15 s, parallel-session independence, missing-pose
error. The test simulates a perfectly tracking arm (measured pose = last
commanded target), so it verifies the policy logic, not the robot or the
simulator; a real score still needs the practice eval.

## M3 — declaration fix for the errored first submission (done 2026-12-09)

Submission `11661db961226a0c` (eval `competition.sim_stage_2_v5`, filed
2026-12-09 07:28 UTC, image
`ghcr.io/toniadreal/phail-policy@sha256:e6f51166…`) ERRORED after 1 min,
no score, on two wire faults, both in the declaration, not the pick logic.
Daily submissions: 1 of 4 used that day.

1. molmo: the platform client could not build the declared stack:
   `AbsolutePositionAction.__init__() missing 2 required positional
   arguments: 'tgt_ee_pose_key' and 'tgt_grip_key'`. The client builds each
   declared codec via `Codec.from_spec_args(**args)`; M2 declared no args
   for `absolute_position_action` and relied on defaults that exist in
   positronic 0.4.13/main but not in the platform's client. Fix: declare
   both keys explicitly (`robot_command.pose`, `target_grip`) plus
   `rotation_rep="quat"`.
2. robolab: the platform sent observations with no `robot_state.ee_pose`
   ("ee_frames stated but pose missing"). The client reads `ee_frames`
   from the server's handshake metadata, and the lightweight model server
   puts `model.metadata` verbatim into that meta without copying the
   declared stack's frame meta (`PolicyServer` copies it; a server of
   another kind must state the frames itself, per
   `docs/connect-your-model.md` "State the end-effector frame"). M2's
   metadata had no `ee_frames` entry at all. Fix: state `ee_frames` in
   the Model metadata (site `gripper`, no offset, for
   `robot_state.ee_pose` and `robot_command.pose`).

The pick phases are unchanged. `test_pick.py` now also asserts the action
args are explicit, the handshake metadata states `ee_frames`, and (when
the `positronic` package is installed, as in CI) that the declared stack
builds via `from_spec_args` exactly as the platform client builds it.

**Verified 2026-12-09:** `test_pick.py` → `M3 PICK TEST PASSED`, exit 0,
in the project `.venv` (positronic-model-server 0.3.5; the client-stack
construction check skips there because the `positronic` package is not
installed) and in CI on positronic 0.4.13 / model-server 0.3.16 /
wire 0.12.10 (workflow run 48286312655: the construction check ran and
passed there, `client-stack construction OK`).

Re-filed 2026-12-09 10:58 UTC as submission `6ce148e494fb1093`
(image `ghcr.io/toniadreal/phail-policy@sha256:c798febb…`, workflow run
48286312655): the platform accepted it as `pending` -- the M2 submission
had errored within a minute, so the declaration faults are fixed at
least as far as stack construction and the first observation go. The
score is still awaited: the platform mails the eval outcome, and
`positronic eval list` will show it once the run finishes. Daily
submissions 2 of 4 used on Dec 9.

## M4 — observation codec + derived ee_frames (done 2026-12-09)

Submission `6ce148e494fb1093` (M3, filed 2026-12-09 10:58 UTC, image
`ghcr.io/toniadreal/phail-policy@sha256:c798febb…`) ERRORED, no score.
`positronic eval list` confirms both M2 and M3 errored. Two declaration
faults, both read from the platform's own mails and the Positronic
sources (repo `Positronic-Robotics/positronic`, main, read 2026-12-09):

1. molmo + robolab: the client could not use the metadata the server
   states: `ValueError("The server states two different ee_frames for
   ['robot_command.pose', 'robot_state.ee_pose']: one in its metadata and
   one in its client stack")` (failure mail 1a25a7b4d002929e, 2026-12-09
   11:05 UTC). Root cause, read from `positronic/policy/remote.py`
   (`_server_frames`): the client compares the metadata `ee_frames`
   against the stack's per key, over the keys the metadata names. The
   stack's frames come from `ChangeEEFrame.meta` = `ee_frames_entry(...)`,
   which dumps each `EEFrame` as `{"site": "gripper", "offset": [0, 0, 0,
   1, 0, 0, 0]}` (`positronic/drivers/roboarm/models.py`: `EEFrame` has
   `site` plus `offset`, serialised as the [tx, ty, tz, qw, qx, qy, qz]
   vector). M3's metadata wrote only `{"site": "gripper"}` per key -- no
   `offset` -- so both named keys differed. Fix: the metadata is now
   derived from the same frame declaration as the `change_ee_frame`
   component (site, transform, keys), so each entry carries site +
   identity offset for all three stack keys, including `robot_command`,
   which M3 omitted.
2. robolab (both runs): the client sent the server no observation fields
   at all. An action codec sends no observation fields; only an
   observation codec selects them (explanatory mail 1a25a0cfe4fe02b8,
   2026-12-09 09:05 UTC, diagnosing run 1: "Put the action codec in
   parallel with an observation codec, as the v3 example in
   docs/connect-your-model.md shows (select_observation_fields beside
   the action codec). The client then sends each field that the
   observation codec selects."). M3 declared no observation codec. Fix:
   `select_observation_fields` in parallel with the action codec,
   identity-mapping exactly the four fields the policy reads
   (`robot_state.ee_pose`, `robot_state.ee_wrench`,
   `robot_state.status`, `grip`). No images, no task, no joints: the
   policy is blind, and the 15 s/call limit starts before the
   observation is sent, so a small observation is also faster.
   `SelectObservationFields.encode` returns only the mapped fields
   (`positronic/policy/codecs/observation.py`), and the action codec's
   `encode` is the base default `{}`, so the parallel's merged
   observation is exactly those four fields (`positronic/policy/codecs/
   base.py`: `_ParallelCodec` merges both encodes; `positronic/policy/
   spec.py`: `parallel` maps to `&`).

The pick phases are unchanged. The `tgt_ee_pose_key` / `tgt_grip_key`
explicit declaration from M3 is kept: the platform's older MolmoSpaces
client requires both arguments. `test_pick.py` now also asserts the
metadata equals the codec-built meta exactly, builds the whole declared
stack via `from_spec` and runs the platform's own `_server_frames`
check on it (CI), verifies the observation codec's encode, and drives a
full pick on a minimal observation carrying only the four selected fields.

**Verified 2026-12-09:** `test_pick.py` → `M4 PICK TEST PASSED`, exit 0,
in a scratch copy on the project `.venv` (positronic-model-server 0.3.5;
the client-stack construction, full-stack build, and observation-codec
checks skip there because the `positronic` package is not installed) and
in CI on positronic 0.4.13 / model-server 0.3.16 / wire 0.12.10 (workflow
run 48301030310: `client-stack construction OK`, `full-stack build OK`
(`_server_frames` passes), `observation-codec encode OK`,
`minimal-observation pick OK`).

Re-filed 2026-12-09 12:24 UTC as submission `6dec5b237b6677d6` (image
`ghcr.io/toniadreal/phail-policy@sha256:43c6de933ea22ad20e9fe5e2a535075ee312a3af5f0ed0c66674d6158ed1fa08`,
workflow run 48301030310): the platform accepted it as `pending`. Daily
submissions 2 of 5 used on Dec 9 before this filing, so this is the 3rd
of the day. The score is still awaited: the platform mails the eval
outcome, and `positronic eval list` shows it once the run finishes.

## M5 — drop ee_wrench, fixed-depth descent (done 2026-12-09)

Submission `6dec5b237b6677d6` (M4, filed 2026-12-09 12:24 UTC, image
`ghcr.io/toniadreal/phail-policy@sha256:43c6de93…`) ERRORED after 8 min,
no score — the first run to get past the declaration checks and execute
real episodes. `positronic eval list` confirms all three TwinTeleop
submissions errored. One observation fault, read from the platform's
failure mail (1a25acac9044bc17, 2026-12-09 12:32 UTC) and the Positronic
sources (repo `Positronic-Robotics/positronic`, main, read 2026-12-09):

molmo.lab_v5 only: `KeyError('robot_state.ee_wrench')` — "The client
stack that the server declares cannot use the answer or the observation".
`SelectObservationFields.encode` is a plain dict lookup
(`{name: data[source] for name, source in mapping.items()}`,
`positronic/policy/codecs/observation.py`), so selecting a field the
client does not send raises KeyError in the client's encode. And the
docs observation table (`docs/connect-your-model.md`) says of
`ee_wrench`: "An arm that does not measure the wrench sends no such
key" — the MolmoSpaces lab simulator evidently measures no wrench.
M4's mapping assumed the table's Franka-rig rows were guaranteed; that
assumption was wrong for the wrench. Fix: drop `robot_state.ee_wrench`
from the observation codec selection (three fields remain: ee_pose,
status, grip — all unconditional per the docs: the pose is sent once
the frame is stated, status "comes on every sample whatever the
status", grip is a plain scalar row) and replace the wrench-force
contact stop with a fixed-depth descent: DESCEND now runs to the floor
(start_z − 0.25 m) unconditionally. Also fixed while testing: the floor
check now tolerates 1e-6 m, because float32 accumulation over 25 steps
of 0.01 m can leave the measured z a hair above the computed floor and
descend one step too far.

The pick phases are otherwise unchanged. `test_pick.py` now drives the
full pick on observations carrying no `ee_wrench` at all, asserts the
selection is exactly the three fields, and checks the floor stop (25
descend calls, z 0.35 → 0.10) instead of the wrench contact spike.

**Verified 2026-12-09:** `test_pick.py` → `M5 PICK TEST PASSED`, exit 0,
in a scratch copy on the project `.venv` (positronic-model-server 0.3.5;
the client-stack construction, full-stack build, and observation-codec
checks skip there because the `positronic` package is not installed) and
in CI on positronic 0.4.13 / model-server 0.3.16 / wire 0.12.10 (workflow
run 48322228424: `client-stack construction OK`, `full-stack build OK`
(`_server_frames` passes), `observation-codec encode OK`,
`minimal-observation pick OK`).

Re-filed 2026-12-09 14:19 UTC as submission `d16484aa09d5a8d` (image
`ghcr.io/toniadreal/phail-policy@sha256:26fdc508d459942eb626400bb0326ad8d095e2a373e3ffef0afb0748e17f9569`, workflow run 48322228424):
the platform accepted it as `pending`. Daily submissions 3 of 5 used on
Dec 9 before this filing, so this is the 4th of the day. The score is
still awaited: the platform mails the eval outcome, and
`positronic eval list` shows it once the run finishes.

## M6 — answer a chunk, codecs wrap the infer call (done 2026-12-09)

Submission `d16484aa09d5a8d` (M5, filed 2026-12-09 14:19 UTC, image
`ghcr.io/toniadreal/phail-policy@sha256:26fdc508…`) ERRORED after 1 min,
no score. `positronic eval list` confirms all four TwinTeleop submissions
errored. One client-side answer fault, read from the platform's failure
mail (1a25b34b0d72cb15, 2026-12-09 14:28 UTC) and reproduced locally
against the old MolmoSpaces client (positronic 0.4.6) by building the
declared stack from its serialized form via `from_spec` and driving it
end-to-end through `ExecutionRuntime` with the real `PickSession.infer`
as the server:

molmo.lab_v5 only: `ValueError('dictionary update sequence element #0 has
length 1; 2 is required')` — "The client stack that the server declares
cannot use the answer or the observation". The fault is in
`TrajectoryPlayer.run` (`positronic/policy/processors.py`),
`commands.update(current_wp.commands)`. The scheduler takes infer's
answer as the chunk — a `Sequence[Commands]` (`InferenceSchedule.run`:
`chunk = call.answer.result()`, then `TrajectoryMerge.plan(chunk, ...)`)
— and the `Trajectory` holds the chunk as-is, so each element becomes
one waypoint's commands. M5's server answered a bare dict,
`{"action": <8-vector>}`; iterating a dict yields its KEYS, so the
single waypoint's commands were the string `"action"`, and
`dict.update("action")` raises exactly this ValueError (element #0 is
`"a"`, length 1). The M4/M5 contrast is timing, not field count: M4
errored at step 0 in the observation encode (KeyError on ee_wrench)
before any answer was ever produced, so it never reached the player;
M5 was the first submission whose observation codec succeeded, so it
was the first to reach the answer path and hit this.

Fix, per the docs v3 example (`docs/connect-your-model.md`:
"Session.infer returns [{...}, ...]", "Return a full ordered chunk"):
the server now answers a one-element chunk, `[{"action": <8-vector>}]`,
AND the parallel codec moves after `chunked_schedule` in the declared
sequence, so it wraps the infer call and decodes the answer into typed
commands before the scheduler plays the chunk (`Sequential`: the first
component is outermost, the last wraps the infer callable — "a codec
around a callable runs wherever that callable runs"). Declaring the
codecs before the schedule left the raw answer undecoded in the playback
path. The pick logic and the three-field observation selection are
unchanged. `test_pick.py` now also drives the declared stack from its
serialized form end-to-end through `ExecutionRuntime` (check 15) and
asserts a full pick with typed `CartesianPosition` commands at every
step — the exact path that errored M5.

**Verified 2026-12-09:** `test_pick.py` → `M6 PICK TEST PASSED`, exit 0,
in the project `.venv` (positronic-model-server 0.3.5; the client-stack
checks skip there because the `positronic` package is not installed),
on the old MolmoSpaces client positronic 0.4.6 / model-server 0.3.7 /
wire 0.12.3 (all client-stack checks ran, including the new check 15),
and on the CI stack positronic 0.4.13 / model-server 0.3.16 /
wire 0.12.10 (all client-stack checks ran, including check 15).

Re-file (if the CI run below passes): the last submission of Dec 9
(4 of 5 used before this filing, so this is the 5th and last of the
day). The score is awaited: the platform mails the eval outcome, and
`positronic eval list` shows it once the run finishes.

## M7 — grasp-verified offset search (done 2026-12-10, r48)

Submission `54f5fc391b74e563` (M6, filed 2026-12-09 17:02 UTC, image
`ghcr.io/toniadreal/phail-policy@sha256:d123a8d4…`) FINISHED with score
**0.016** (MolmoSpaces 0.010, RoboLab 0.023; ran 2 h 41 min; score mail
1a25c6364233cce3, 2026-12-09 19:59 UTC) — the first TwinTeleop submission
to complete instead of erroring, and the current final entry ahead of
the Dec 13 23:59 UTC close. The blind pick scores only when the task
object sits under the start pose, so M7 adds grasp verification + an
offset search on the SAME three observation fields (no new fields, no
perception):

- After CLOSE, a VERIFY phase reads the measured `grip`. The lab gripper
  fully closes at ~0.90 when empty (Dec 2 organiser mail); an object in
  the jaws blocks full closure, so a reading below 0.85 means the grasp
  held and the policy LIFTS. A reading at/above 0.85 means the gripper
  closed empty, so the policy opens it, rises to the start height, shifts
  to the next search offset and tries again.
- Search offsets, in order: centre, +0.06 x, −0.06 x, +0.06 y, −0.06 y,
  centre again. The tour ends back at the centre, so with an echo-style
  grip reading (a client that reports the commanded grip instead of
  measuring it) the end state is exactly M6's: centre pick, lift, hold.
- A call budget (300 calls) abandons the tour for the final centre
  attempt, so a tight episode budget cannot strand the arm mid-search.
- A missing or non-finite grip reads 0.0, which is below the threshold
  and proceeds to LIFT — the M6 end state.

One assumption is new and is stated, not hidden: `grip` must be the
MEASURED gripper position (the docs observation table lists it as a
robot-state scalar, 0 = open, 1 = closed). If a client instead echoed
the commanded target, VERIFY would always read 0.90 and M7 would
degrade to M6's end state after the full tour. The 0.85 threshold is a
heuristic: a very thin object may let the gripper close past it and be
missed.

FINAL-ENTRY RULE (Dec 8 organiser mail): the final entry is the LAST
scored stage-2 submission before the close, whatever its score — a
scored M7 replaces the 0.016 even if it scores lower; a failed M7 does
not. Dec 10 brings 5 fresh submissions.

**Verified 2026-12-10 (r48):** `test_pick.py` → `M7 PICK TEST PASSED`,
exit 0, in the project `.venv` (positronic-model-server 0.3.5; the
client-stack checks skip there) AND re-run from an isolated copy of
`server.py` + `test_pick.py` (exit 0). New check 16 drives the
grasp-verified search on minimal observations: (a) object at the
centre — one attempt, LIFT starts at call 58; (b) object at +0.06 x —
the centre attempt reads an empty close, RETRY moves to +0.06, the
second attempt reads the blocked grip and LIFT holds it at x = 0.46;
(c) no object, echo grip — the tour visits +0.06 and −0.06 in x and
ends back at the centre with the M6 end state. Check 15's end-to-end
loop now covers the full six-attempt tour (900 steps). CI verification
on positronic 0.4.13 (including check 15) happens in the filing run.

## M8 — wrist-camera visual servo (done 2026-12-13, filing today)

M7 submission `74865c0b939777c3` (filed 2026-12-10 04:15 UTC) FINISHED
with molmo.stage_2 0.02, molmo.lab_v5 0.0, robolab.stage_2 0.0483,
robolab.lab_v5 0.0 (platform status read 2026-12-13 via the fixed
`phail-status.yml`, run 49064238083) — Total ≈ 0.0163, level with M6.
The blind offset search did not move the board, so M8 adds perception on
one new field, `image.wrist`, which the wire contract guarantees for
every eval target (unlike `robot_state.ee_wrench`, whose conditional
presence errored M4/M5). Design is fallback-first:

- PROBE measures the pixel-per-metre Jacobian by moving the EE +0.03 m
  in x then y and tracking the blob centroid — no camera calibration or
  sign convention is assumed.
- SERVO centres the blob under the gripper with `J^-1` moves; the servo
  point becomes attempt 0 and the M7 tour runs around it, still ending
  at the home centre.
- One gated mid-descent re-centring (Jacobian rescaled by height ratio).
- Detection is colour-agnostic (border-median background, bottom strip
  excluded for the gripper fingers). Any failure — no blob, degenerate
  Jacobian, exception — turns vision off and the policy is exactly M7.

**Verified 2026-12-13:** `test_pick.py` → `M8 PICK TEST PASSED`, exit 0,
in the project `.venv` and re-run from an isolated copy. New check 17
drives a synthetic wrist camera (height-scaled pinhole model, finger
occlusion in the bottom strip): (a) object at (+0.05, −0.04), unreachable
by any M7 tour offset, is grasped on attempt 0 after probe + servo;
(b) a pixel-static clutter blob yields a degenerate Jacobian, vision
turns off, and the M7 tour grasps at +0.06 x. CI (positronic 0.4.13)
re-runs the full-stack checks in the filing run. Filed 2026-12-13 ahead
of the 23:59 UTC close; score awaited — a scored M8 replaces the M7
final entry, an errored one does not.

## M8.1 — servo attempt prepended to the M7 tour (2026-12-13)

M8 submission `6067a507838d0bf2` partial scores at 06:34 UTC:
molmo.stage_2 0.02 (level with M7), robolab.stage_2 0.0383 (M7: 0.0483),
lab evals still running (M6/M7 lab scores were 0.0; M8 has no place
phase, so ~0 expected) — projected Total ≈ 0.0139, below M7's 0.0163.
Diagnosis: M8's tour-around-the-servo-point can destroy M7 coverage
when the servo point is wrong (an object at home+0.06x is unreachable
from a servo point at home−0.05x), and the mid-descent correction was
unproven. M8.1 fixes the structure: a converged servo point is
PREPENDED as one extra attempt in front of the full M7 tour; an
unconverged or lost servo falls back to plain M7; the mid-descent
correction is removed. Verified 2026-12-13: `M8.1 PICK TEST PASSED`
incl. new check 17c (decoy blob at −0.05x, object at +0.06x: servo
attempt fails, M7 tour still grasps). Filed 2026-12-13; if M8.1 scores
below M7, the M7 image (sha256:bff3ba5c…) is re-filed last so the final
entry stands at the better policy — the final-entry rule (last scored
submission sent before the close) makes submission order the team's
choice of final policy, disclosed here rather than hidden.

## Final scores (2026-12-13, close 23:59 UTC)

- M8 `6067a507838d0bf2` FINISHED: molmo.stage_2 0.02, molmo.lab_v5 0.0,
  robolab.stage_2 0.0383, robolab.lab_v5 0.0 → Total ≈ 0.0139.
- M8.1 `301ac5b971180ffc` FINISHED 10:27 UTC: molmo.stage_2 0.02,
  molmo.lab_v5 0.0, robolab.stage_2 0.04833333432674408,
  robolab.lab_v5 0.0 → Total ≈ 0.0163, identical to M7 on every eval.
  The prepended servo attempt changed no scored episode outcome versus
  M7 (vision either stayed off or its attempts matched the tour's), but
  it restored the robolab.stage_2 points M8's tour-around-servo-point
  had lost. M8.1 is the final entry; no M7 refile was needed.
- Honest read: wrist-camera blob servoing did not beat the blind
  grasp-verified tour on this board. Lab tasks stayed 0 across M6-M8.1
  (no place phase), and standard-task gains need object-level
  perception (task-conditioned detection + placement), not colour-blob
  centring. The M8/M8.1 code, tests and this analysis stand as the
  portfolio record of the attempt.

## Verify

```bash
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python test_pick.py   # expect: M8.1 PICK TEST PASSED
```

## Open items (after M4)

- Practice eval + submission run through the GitHub Actions route:
  `.github/workflows/phail-eval.yml` (workflow_dispatch) installs
  positronic 0.4.13, runs `test_pick.py`, builds + pushes
  `ghcr.io/toniadreal/phail-policy:m7`, then files the eval with
  `positronic eval run --eval competition.sim_stage_2_v5` using the
  `PHAIL_API_KEY` repo secret. This VM cannot run the eval itself
  (EDQUOT blocks the 0.4.13 install; the local Docker daemon cannot
  start containers). M2 was filed as submission `11661db961226a0c` and
  errored; M3 as submission `6ce148e494fb1093` and errored; M4 as
  submission `6dec5b237b6677d6` and errored; M5 as submission
  `d16484aa09d5a8d` and errored; M6 as submission `54f5fc391b74e563`,
  FINISHED with score 0.016 (current final entry); M7 is ready to file
  as the first submission of Dec 10 (5 fresh quota). The test step in
  the workflow no longer has `continue-on-error`: a test failure stops
  the run before any image is built or eval filed (M6's run had the
  flag; the M7 commit removes it).
- API key lives only as the `PHAIL_API_KEY` repo secret; never put it
  in the repo. The `/enter` page does not display the key (only a
  Rotate button); the secret holds the working key.
- Credits: 30 Positronic credits/week go only to *active* teams (own-policy
  submission in the last 7 days beating a baseline). TwinTeleop has two
  errored submissions and no score yet, so no credits until a scoring
  submission lands.
```

## Competition rules absorbed (Dec 4 mail + rules page, 2026-12-07; Dec 8 mail + updates page, 2026-12-09)

- Daily submission limit is **5** (from Dec 9 11:05 UTC mail, resets 00:00 UTC;
  was 4 from Dec 8, 3 from Dec 4, 2 from Nov 28).
- Final entries close **Dec 13 23:59 UTC / Dec 14 07:59 Beijing**. Final entry
  = last stage-2 submission before the close that gets a score; a failed
  submission does not replace it. Board shows each team's final entry since
  Dec 8 16:51 UTC. After the close, final entries re-run on unpublished
  tasks and that run picks the finalists. The platform keeps a copy of each
  final-entry image by digest.
- 30 more credits (Dec 8 grant) only for active teams; TwinTeleop has no
  submission yet, so no credits. Unused grant credits expire at the close.
- Office hours Mon Dec 7, 10:00–11:00 UTC (18:00–19:00 Beijing),
  meet.google.com/oiw-rwgq-puk — user-only step if attending.
- 15 s/call now starts BEFORE the observation is sent; keep observations
  small. Server has 30 min to answer the first readiness check.
- Platform can run the image in several copies; the server must be stateless
  across copies. No joint torque bias in lab tasks; container-rise >3 cm
  fails put-in-container tasks; lab-task gripper fully closed at ~0.90.
- Practice eval `molmo.franka_pick_mini` (+ strict variants); submit via
  `positronic eval run` pinned by digest; scripted policies permitted.
