# TwinTeleop PhAIL policy server

Scripted policy server for the Nebius x Positronic Physical AI Competition
(PhAIL), team TwinTeleop. Deadline: **2026-12-13 23:59 UTC / 2026-12-14 07:59
Beijing**. Submissions: 3/day. Stage-2 board set is `competition.sim_stage_2_v5`.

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

## Verify

```bash
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python test_pick.py   # expect: M2 PICK TEST PASSED
```

## Open items (after M2)

- Practice eval + submission are BLOCKED on installing `positronic` 0.4.13
  (for `positronic eval run` and the strict evals): the 2026-12-09 r47
  `pip download` of the 0.4.13 source distribution failed this VM's
  execution-risk check, so nothing was installed, extracted, or imported
  from it (tarball deleted). Needs the user to approve proceeding in plain
  words; until then no practice eval and no submission can run from here.
  Docker is also not installed on this VM (`docker: command not found`) and
  the submission builds the image locally — same approval needed.
- API key still to retrieve from the signed-in `/enter` page
  (competition.phail.ai) — browser step, not yet retrieved; needed for
  `positronic eval run`.
- Re-test against positronic-model-server **0.3.16** / positronic-wire
  **0.12.10** (what positronic 0.4.13's metadata requires); M2 passed on
  0.3.5. Docker build untested (no docker on this VM).
- Credits: 30 Positronic credits/week go only to *active* teams (own-policy
  submission in the last 7 days beating a baseline). TwinTeleop has no
  submission yet, so no credits until the first scoring submission lands.
  The Dec 8 grant (30 more credits) went only to teams that already
  qualified; TwinTeleop did not.
```

## Competition rules absorbed (Dec 4 mail + rules page, 2026-12-07; Dec 8 mail + updates page, 2026-12-09)

- Daily submission limit is **4** (from Dec 8 12:12 UTC, resets 00:00 UTC;
  was 3 from Dec 4, 2 from Nov 28).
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
