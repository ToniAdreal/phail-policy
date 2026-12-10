"""TwinTeleop PhAIL scripted pick policy server -- M7 (grasp-verified offset search).

Speaks the Positronic policy API (protocol v3) on port 8000 with no arguments,
per the Physical AI Competition rules (competition.phail.ai/rules):

* one Docker image for amd64; the server starts with no arguments; no network
  at run time; submitted with ``positronic eval run`` pinned by digest.
* per call the policy gets the wrist camera, the two shoulder cameras, the
  robot state (end-effector pose, joint angles, joint speeds), the gripper and
  the task in words; it answers with arm commands + gripper target within 15 s.

Wire contract pinned from the official Positronic sources (read as text,
2026-12-09, from the Positronic-Robotics/positronic repo, main):
``docs/connect-your-model.md`` (wire format, observation/action tables, the
v3 example with ``select_observation_fields`` beside the action codec),
``positronic/policy/codecs/README.md`` (codec catalog),
``positronic/policy/codecs/{action,base,geometry,observation}.py``,
``positronic/policy/{remote,sequential,spec}.py`` and
``model_server/positronic_model_server/spec.py`` (stack composition), plus
``positronic_model_server`` 0.3.5 ``server.py`` (handshake meta).
* ``Model`` / ``Session`` / ``ModelServer`` + ``WebsocketWire`` /
  ``ServedHostPort`` from ``positronic_model_server`` 0.3.5 (installed).
* Declared stack (all names/versions resolve in the 0.4.13 client registry):
  - ``change_ee_frame`` v2 (site ``gripper``, identity transform): states
    ``ee_frames`` for ``robot_state.ee_pose`` / ``robot_command.pose`` /
    ``robot_command``.
  - ``chunked_schedule`` v2 (fps=20): paces inference calls.
  - ``select_observation_fields`` v1 in parallel with the action codec,
    AFTER the schedule (the v3 example order in
    ``docs/connect-your-model.md``): the parallel codec wraps the infer
    call, so it encodes the observation the server receives and decodes
    the answer into typed commands BEFORE the scheduler plays the chunk.
    Declaring the codecs before the schedule left the raw answer
    undecoded in the playback path (M6 note below).
    The observation codec selects the client to send exactly the fields
    the policy reads (``robot_state.ee_pose``, ``robot_state.status``,
    ``grip``), identity mapping, nothing else. Without an observation
    codec the client sends no observation fields at all (platform mail
    2026-12-09 09:05 UTC).
    ``robot_state.ee_wrench`` is NOT selected: the MolmoSpaces client
    sends no such key (M5 note below), and selecting it raises KeyError
    in the client's encode.
  - ``absolute_position_action`` v1 (``tgt_ee_pose_key`` =
    ``robot_command.pose``, ``tgt_grip_key`` = ``target_grip``,
    ``rotation_rep`` = quat, declared explicitly): decodes the server's
    ``action`` answer, an 8-D float32 vector [x, y, z, qw, qx, qy, qz, grip],
    into a ``CartesianPosition`` command + ``target_grip``. (Codec base
    ``WIRE_VERSION`` is 1.)
* Model metadata states ``ee_frames`` derived from the same frame
  declaration as the ``change_ee_frame`` component (see M4 note below):
  the platform client compares the metadata frames against the stack's
  frames per key (``RemotePolicy._server_frames``) and refuses any
  difference, so the two must be identical.
* Observation keys the server receives: ``robot_state.ee_pose`` (7,) x, y, z,
  qw, qx, qy, qz (quaternion wxyz, grip point, rig frame);
  ``grip`` scalar in [0, 1]; ``robot_state.status`` scalar. No wrench, no
  images, no task, no joints: the policy is blind and reads none of them.
* Result: ``[{"action": np.float32[8]}]`` -- a one-element ordered action
  chunk (M6: the scheduler takes infer's answer as the chunk, a sequence
  of per-timestep records; a bare dict is iterated as its keys). Grip is a
  closure scalar in [0, 1].

M7 (2026-12-10): submission 54f5fc391b74e563 (M6, filed 2026-12-09 17:02 UTC)
FINISHED with score 0.016 (MolmoSpaces 0.010, RoboLab 0.023; run 2 h 41 min;
failure/score mail 1a25c6364233cce3, 2026-12-09 19:59 UTC) -- the first
TwinTeleop submission to complete instead of erroring, and the current final
entry ahead of the Dec 13 23:59 UTC close. The blind pick scores only when
the object sits under the start pose, so M7 adds grasp verification + an
offset search on the SAME observation fields (no new fields, no perception):
after CLOSE, VERIFY reads the measured ``grip``. The lab gripper fully
closes at ~0.90 when empty (Dec 2 organiser mail); an object in the jaws
blocks full closure, so a measured grip below GRIP_HELD_MAX means something
is held and the policy LIFTS. If the gripper closed fully (empty), the
policy opens it, moves to the next search offset and tries again, and ends
the tour back at the centre -- so with an echo-style grip reading the end
state is exactly M6's (centre pick, lift, hold). A call budget
(MAX_SEARCH_CALLS) abandons the tour for the final centre attempt so a
tight episode budget cannot strand the arm mid-search. The measured-grip
reading is the one assumption M7 adds: the docs observation table lists
``grip`` as a robot-state scalar (the gripper position, 0 = open, 1 =
closed); if a client instead echoed the commanded target, VERIFY would
always read 0.90 and M7 would degrade to M6's end state after the full
tour. FINAL-ENTRY RULE (Dec 8 organiser mail): the final entry is the LAST
scored stage-2 submission before the close, whatever its score -- a scored
M7 replaces the 0.016 even if it scores lower; a failed M7 does not.

M6 (2026-12-09): submission d16484aa09d5a8d (M5, filed 2026-12-09 14:19 UTC)
errored after 1 min, no score, on a client-side answer fault:
  molmo.lab_v5: ``ValueError('dictionary update sequence element #0 has
  length 1; 2 is required')`` (failure mail 1a25b34b0d72cb15, 2026-12-09
  14:28 UTC). Root cause, reproduced locally against the old MolmoSpaces
  client (positronic 0.4.6) by building the declared stack from its
  serialized form via ``from_spec`` and driving it end-to-end through
  ``ExecutionRuntime`` with the real ``PickSession.infer`` as the server:
  the fault is in ``TrajectoryPlayer.run``
  (``positronic/policy/processors.py``), ``commands.update(current_wp.
  commands)``. The schedule takes infer's answer as the chunk -- a
  ``Sequence[Commands]`` (``InferenceSchedule.run``: ``chunk = call.answer.
  result()``, then ``TrajectoryMerge.plan(chunk, ...)``) -- and the
  ``Trajectory`` holds the chunk as-is, so each element becomes one
  waypoint's commands. M5's server answered a bare dict, ``{"action":
  <8-vector>}``; iterating a dict yields its KEYS, so the single waypoint's
  commands were the string ``"action"``, and ``dict.update("action")``
  raises exactly this ValueError (element #0 is ``"a"``, length 1). The
  M4/M5 contrast is timing, not field count: M4 errored at step 0 in the
  observation encode (KeyError on ee_wrench) before any answer was ever
  produced, so it never reached the player; M5 was the first submission
  whose observation codec succeeded, so it was the first to reach the
  answer path and hit this. Fix, per the docs v3 example
  (``docs/connect-your-model.md``: "Session.infer returns
  [{...}, ...]", "Return a full ordered chunk"): the server now answers a
  one-element chunk, ``[{"action": <8-vector>}]``, AND the parallel codec
  moves after ``chunked_schedule`` in the declared sequence, so it wraps
  the infer call and decodes the answer into typed commands before the
  scheduler plays the chunk (``Sequential``: the first component is
  outermost, the last wraps the infer callable -- "a codec around a
  callable runs wherever that callable runs"). The pick logic and the
  three-field observation selection are unchanged.

M5 (2026-12-09): submission 6dec5b237b6677d6 (M4, filed 2026-12-09 12:24 UTC)
errored after 8 min, no score -- the first run to get past the declaration
checks and execute real episodes -- on one observation fault:
  molmo.lab_v5: ``KeyError('robot_state.ee_wrench')`` (failure mail
  1a25acac9044bc17, 2026-12-09 12:32 UTC; only the molmo.lab_v5 part is
  named). Root cause, read from the official sources:
  ``SelectObservationFields.encode`` is a plain dict lookup,
  ``{name: data[source] for name, source in mapping.items()}``
  (``positronic/policy/codecs/observation.py``), so selecting a field the
  client does not send raises KeyError in the client's encode. And the
  docs table (``docs/connect-your-model.md``) says of ``ee_wrench``:
  "An arm that does not measure the wrench sends no such key" -- the
  MolmoSpaces lab simulator evidently measures no wrench, so it sends no
  such key. M4's mapping assumed the table's Franka-rig rows were
  guaranteed; that assumption was wrong for the wrench. Fix: drop
  ``robot_state.ee_wrench`` from the observation codec selection (three
  fields remain: ee_pose, status, grip -- all unconditional per the docs:
  the pose is sent once the frame is stated, status "comes on every
  sample whatever the status", grip is a plain scalar row) and replace
  wrench contact detection with a fixed-depth descent: DESCEND now runs
  to the floor (start_z - 0.25 m) unconditionally. The pick phases are
  otherwise unchanged.

M4 (2026-12-09): submission 6ce148e494fb1093 (M3, filed 2026-12-09 10:58 UTC)
errored, no score, on two declaration faults -- one new, one the root cause
the M3 fix had not reached:
  1. molmo + robolab: the client could not use the metadata the server
     states -- ``ValueError("The server states two different ee_frames
     for ['robot_command.pose', 'robot_state.ee_pose']: one in its metadata
     and one in its client stack")``. Root cause, read from
     ``positronic/policy/remote.py`` (``_server_frames``): the client
     compares the metadata ``ee_frames`` against the stack's per key, over
     the keys the metadata names. The stack's frames come from
     ``ChangeEEFrame.meta`` = ``ee_frames_entry(...)``, which dumps each
     ``EEFrame`` as ``{"site": "gripper", "offset": [0, 0, 0, 1, 0, 0, 0]}``
     (``positronic/drivers/roboarm/models.py``: ``EEFrame`` has ``site``
     plus ``offset``, serialised as the [tx, ty, tz, qw, qx, qy, qz]
     vector). M3's metadata wrote only ``{"site": "gripper"}`` per key --
     no ``offset`` -- so both named keys differed. Fix: the metadata is
     now derived from the same frame declaration as the component (site,
     transform, keys), so each entry is ``{"site": "gripper", "offset":
     [0, 0, 0, 1, 0, 0, 0]}`` for all three stack keys, including
     ``robot_command``, which M3 omitted. The test asserts the metadata
     equals ``ChangeEEFrame.from_spec_args(...).meta["ee_frames"]``
     exactly, and runs the platform's own ``_server_frames`` check.
  2. robolab (both runs): the client sent the server no observation fields
     at all. An action codec sends no observation fields; only an
     observation codec selects them (platform mail 2026-12-09 09:05 UTC:
     "Put the action codec in parallel with an observation codec, as the
     v3 example in docs/connect-your-model.md shows
     (select_observation_fields beside the action codec). The client then
     sends each field that the observation codec selects."). M3 declared
     no observation codec. Fix: ``select_observation_fields`` in parallel
     with the action codec, identity-mapping exactly the four fields the
     policy reads. ``SelectObservationFields.encode`` returns only the
     mapped fields (``positronic/policy/codecs/observation.py``), and the
     action codec's ``encode`` is the base default ``{}``, so the
     parallel's merged observation is exactly those four fields.
  The pick phases (APPROACH/DESCEND/CLOSE/LIFT/HOLD) are unchanged. The
  ``tgt_ee_pose_key`` / ``tgt_grip_key`` explicit declaration from M3 is
  kept: the platform's older MolmoSpaces client requires both arguments
  (``AbsolutePositionAction.__init__() missing 2 required positional
  arguments`` was the M2 molmo fault).

M3 (2026-12-09): submission 11661db961226a0c errored after 1 min, no score,
on two wire faults, both in the declaration, not the pick logic:
  1. molmo: the platform client could not build the declared stack --
     ``AbsolutePositionAction.__init__() missing 2 required positional
     arguments: 'tgt_ee_pose_key' and 'tgt_grip_key'``. The platform's
     codec version requires both keys; M2 declared none and relied on
     defaults that exist in positronic 0.4.13/main but not in the
     platform's client. Fixed by declaring both keys explicitly (plus
     ``rotation_rep="quat"``) with the canonical values from
     ``positronic.keys`` (``TARGET_EE_POSE`` = ``robot_command.pose``,
     ``TARGET_GRIP`` = ``target_grip``).
  2. robolab: the platform sent observations with no ``robot_state.ee_pose``
     ("ee_frames stated but pose missing"). The client reads ``ee_frames``
     from the server's handshake metadata, and the lightweight model
     server puts ``model.metadata`` verbatim into that meta without
     copying the declared stack's frame meta (``PolicyServer`` does copy
     it; a server of another kind must state the frames itself, per
     ``docs/connect-your-model.md`` "State the end-effector frame").
     M2's metadata had no ``ee_frames`` entry at all. Fixed by stating
     ``ee_frames`` in the Model metadata (site ``gripper``, no offset).
     M4 supersedes this fix: the entry needs the ``offset`` too (fault 1
     above).
  The pick phases (APPROACH/DESCEND/CLOSE/LIFT/HOLD) are unchanged.

M2 policy: BLIND CARTESIAN PICK. It is honest about what it does not know:
no perception runs on this server, so the object position is unknown and the
arm descends vertically from wherever the episode starts it, closes the
gripper, and lifts. It scores only when the task object sits under the start
pose. M7 (see the M7 note above) keeps the same blind pick as each attempt
but verifies the grasp from the measured grip and retries at search offsets
around the start pose when the gripper closed empty. Phases, driven by the
live ``ee_pose``:
  APPROACH: hold the start pose ~1 s (20 calls) so the arm settles.
  DESCEND: step the target down 0.01 m/call, keeping x/y/quaternion at the
    current attempt offset, until the floor (start_z - 0.25 m). M5 removed the
    wrench-force contact stop: the MolmoSpaces client sends no
    ``robot_state.ee_wrench`` (see M5 note), so the descent is fixed-depth.
  CLOSE: hold position, grip -> 0.90 (lab gripper fully closed ~0.90, per the
    Dec 2 organiser mail), for 10 calls.
  VERIFY (M7): read the measured ``grip`` once the gripper has settled. A
    reading below GRIP_HELD_MAX (0.85) means an object blocks full closure,
    so the grasp held and the policy goes to LIFT. A reading at/above it
    means the gripper closed empty, so the policy goes to RETRY -- unless
    this is the last attempt or the search call budget is spent, in which
    case it goes to LIFT anyway (final centre attempt, M6 end state).
  RETRY (M7): open the gripper, rise to the start height, shift x/y to the
    next search offset, then DESCEND. At most RETRY_MAX_CALLS calls; the
    move then proceeds regardless.
  LIFT: step the target up 0.01 m/call to start_z + 0.05 m, grip held 0.90.
  HOLD: keep the lifted pose.
Safety: every target is clamped to a box around the start pose
(|dx|, |dy| <= 0.10 m, z in [start_z - 0.30, start_z + 0.20]); each call moves
the target at most 0.02 m; grip is clamped to [0, 1]; a non-finite reading
holds the last target; a faulted arm (``robot_state.status`` == 3) holds.

Run locally: ``python server.py`` (binds 0.0.0.0:8000).
Docker: see Dockerfile (amd64, no network at run time).

M1 history: the hold-policy scaffold (joint-space echo) was verified
2026-12-08 (r46, ``M1 WIRE TEST PASSED``, exit 0) and is superseded by this
file; the verification record stays in the README.
"""

import logging

import numpy as np
from positronic_model_server.server import Model, ModelServer, Session
from positronic_model_server.server_wire import ServedHostPort
from positronic_model_server.spec import component, parallel, sequence
from positronic_model_server.websocket_wire import WebsocketWire

NUM_JOINTS = 7

# Phases of one episode.
APPROACH = "approach"
DESCEND = "descend"
CLOSE = "close"
VERIFY = "verify"      # M7: read the measured grip, held or empty?
RETRY = "retry"        # M7: open, rise, shift to the next search offset
LIFT = "lift"
HOLD = "hold"

APPROACH_CALLS = 20      # ~1 s at the 20 fps chunked schedule
CLOSE_CALLS = 10         # ~0.5 s to let the gripper finish closing
VERIFY_CALLS = 1         # the gripper settled during CLOSE; one read decides
RETRY_MAX_CALLS = 40     # move to the next offset, then descend regardless
DESCEND_STEP = 0.01      # m per call (0.20 m/s at 20 fps)
LIFT_STEP = 0.01         # m per call
DESCEND_MAX = 0.25       # m below the start height, hard floor
FLOOR_EPS = 1e-6         # m tolerance on the floor check: float32
                         # accumulation over 25 steps of 0.01 m can leave the
                         # measured z a hair above the computed floor, so an
                         # exact <= would descend one step too far
LIFT_HEIGHT = 0.05       # m above the start height at the end of LIFT
GRIP_CLOSED = 0.90       # lab gripper fully closed at ~0.90 (Dec 2 mail)
GRIP_OPEN = 0.0
GRIP_HELD_MAX = 0.85     # M7: measured grip below this after CLOSE means an
                         # object blocks full closure, so the grasp held.
                         # Empty closes to ~0.90; a thin object may read
                         # above this and be missed -- a documented
                         # heuristic, not a measurement.
MAX_STEP = 0.02          # m per call, hard cap on target motion
BOX_XY = 0.10            # m around the start pose, horizontal
BOX_Z_BELOW = 0.30       # m below the start pose
BOX_Z_ABOVE = 0.20       # m above the start pose
# M7: search offsets (dx, dy) in metres around the start pose, tried in
# order. The tour ends back at the centre, so the worst case (no object
# found, or a grip reading that echoes the command) ends exactly where M6
# ended: a centre pick, lift, hold. All offsets sit inside the BOX_XY clamp.
SEARCH_OFFSETS = [(0.0, 0.0), (0.06, 0.0), (-0.06, 0.0), (0.0, 0.06), (0.0, -0.06), (0.0, 0.0)]
MAX_SEARCH_CALLS = 300  # M7: past this, abandon the tour for the final
                         # centre attempt so a tight episode budget cannot
                         # strand the arm mid-search.

# The end-effector frame, declared once and used for both the
# change_ee_frame component and the handshake metadata below. The platform
# client compares the two per key (RemotePolicy._server_frames) and refuses
# any difference, so they must come from one declaration, not two
# hand-written dicts.
EE_FRAME_SITE = "gripper"
EE_FRAME_TRANSFORM = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]  # identity, [tx, ty, tz, qw, qx, qy, qz]
EE_FRAME_KEYS = ["robot_state.ee_pose", "robot_command.pose", "robot_command"]


def _ee_frames():
    """The ``ee_frames`` metadata entry, derived from the frame declaration
    above: one entry per stack key, each ``{"site", "offset"}`` exactly as
    ``ChangeEEFrame.meta`` (``ee_frames_entry``) dumps an ``EEFrame`` --
    the offset is the identity transform vector, not omitted. The test
    asserts this equals the codec-built meta exactly."""
    return {
        key: {"site": EE_FRAME_SITE, "offset": list(EE_FRAME_TRANSFORM)}
        for key in EE_FRAME_KEYS
    }


# Fields the pick policy reads. The observation codec selects exactly these
# (identity mapping, so the server code keeps reading the same keys) and the
# client sends nothing else: no images, no task, no joints. Selecting a
# field a client does not send raises KeyError in the client's encode, so
# this mapping names only fields the wire contract guarantees for every
# client (docs/connect-your-model.md observation table): the pose, sent
# once the frame is stated; status, which "comes on every sample whatever
# the status"; grip, a plain scalar row. robot_state.ee_wrench is
# deliberately NOT here: the docs say "An arm that does not measure the
# wrench sends no such key", and the MolmoSpaces lab client sends none --
# selecting it errored the M4 submission (KeyError, failure mail
# 1a25acac9044bc17). The policy reads no wrench anywhere now.
OBSERVATION_FIELDS = {
    "robot_state.ee_pose": "robot_state.ee_pose",
    "robot_state.status": "robot_state.status",
    "grip": "grip",
}

CLIENT_STACK = sequence(
    component(
        "change_ee_frame",
        version=2,
        site=EE_FRAME_SITE,
        transform=list(EE_FRAME_TRANSFORM),
        keys=list(EE_FRAME_KEYS),
    ),
    component("chunked_schedule", version=2, fps=20),
    parallel(
        component(
            "select_observation_fields",
            version=1,
            mapping=dict(OBSERVATION_FIELDS),
        ),
        component(
            "absolute_position_action",
            version=1,
            # Declared explicitly: the platform client builds this codec from
            # the declared args and its older version requires both keys (no
            # defaults). Canonical values from positronic.keys.
            tgt_ee_pose_key="robot_command.pose",
            tgt_grip_key="target_grip",
            rotation_rep="quat",
        ),
    ),
)


def _pose(observation):
    """End-effector pose as (xyz(3,), quat wxyz(4,)), or None if unusable."""
    raw = observation.get("robot_state.ee_pose")
    if raw is None:
        return None
    try:
        pose = np.asarray(raw, dtype=np.float32).reshape(7)
    except (ValueError, TypeError):
        return None
    if not np.all(np.isfinite(pose)):
        return None
    return pose[:3], pose[3:]


def _grip(observation):
    try:
        grip = float(np.asarray(observation.get("grip", 0.0), dtype=np.float32).reshape(-1)[0])
    except (ValueError, TypeError, IndexError):
        return 0.0
    return min(max(grip, 0.0), 1.0) if np.isfinite(grip) else 0.0


class PickSession(Session):
    """One episode: a blind Cartesian pick from the episode start pose.

    No state beyond the latched start pose, the phase, and per-phase
    counters, so the server is stateless across copies and sessions.
    """

    def __init__(self) -> None:
        super().__init__(CLIENT_STACK, max_in_flight=1)
        self.calls = 0
        self.phase = APPROACH
        self.phase_calls = 0
        self.home_xyz = None
        self.home_quat = None
        self.target_xyz = None
        self.target_grip = GRIP_OPEN
        # M7: which search offset the current attempt uses. The attempt's
        # x/y is home_xy + SEARCH_OFFSETS[attempt]; the tour ends at the
        # centre (last entry), so the worst case is M6's end state.
        self.attempt = 0

    def _offset_xy(self):
        dx, dy = SEARCH_OFFSETS[self.attempt]
        return self.home_xyz[0] + dx, self.home_xyz[1] + dy

    def _latch_home(self, observation):
        pose = _pose(observation)
        if pose is None:
            return False
        xyz, quat = pose
        self.home_xyz = xyz.copy()
        self.home_quat = quat.copy()
        self.target_xyz = xyz.copy()
        return True

    def _clamp_target(self, xyz):
        lo = self.home_xyz + np.array([-BOX_XY, -BOX_XY, -BOX_Z_BELOW], dtype=np.float32)
        hi = self.home_xyz + np.array([BOX_XY, BOX_XY, BOX_Z_ABOVE], dtype=np.float32)
        return np.minimum(np.maximum(xyz, lo), hi)

    def _step_toward(self, goal_xyz):
        delta = goal_xyz - self.target_xyz
        step = np.linalg.norm(delta)
        if step > MAX_STEP:
            delta = delta * (MAX_STEP / step)
        self.target_xyz = self._clamp_target(self.target_xyz + delta.astype(np.float32))

    def _set_phase(self, phase):
        self.phase = phase
        self.phase_calls = 0

    def infer(self, observation):
        self.calls += 1
        self.phase_calls += 1
        if self.home_xyz is None and not self._latch_home(observation):
            # The harness sends ee_pose on every call once ee_frames is
            # stated, so a missing pose means a broken client, not a
            # transient. Fail the episode loudly rather than command a
            # wild Cartesian target (e.g. the rig origin) blind.
            raise RuntimeError(
                "no robot_state.ee_pose in observation; ee_frames stated but pose missing"
            )

        pose = _pose(observation)
        measured_xyz = pose[0] if pose is not None else self.target_xyz
        status = observation.get("robot_state.status")
        faulted = status is not None and int(status) == 3

        if faulted:
            # Faulted arm: hold the current target, do not command motion.
            pass
        elif self.phase == APPROACH:
            self.target_xyz = self.home_xyz.copy()
            self.target_grip = GRIP_OPEN
            if self.phase_calls >= APPROACH_CALLS:
                self._set_phase(DESCEND)
        elif self.phase == DESCEND:
            self.target_grip = GRIP_OPEN
            # Fixed-depth descent: no wrench contact stop (M5 -- the
            # MolmoSpaces client sends no robot_state.ee_wrench, so the
            # policy cannot sense contact; it descends to the floor).
            # M7: descend toward the current attempt's offset. RETRY
            # already moved the target there; if it exited early on its
            # call cap, the step cap still converges x/y while descending.
            ox, oy = self._offset_xy()
            floor = self.home_xyz[2] - DESCEND_MAX
            if measured_xyz[2] <= floor + FLOOR_EPS:
                self._set_phase(CLOSE)
            else:
                goal = np.array([ox, oy, max(self.target_xyz[2] - DESCEND_STEP, floor)], dtype=np.float32)
                self._step_toward(goal)
        elif self.phase == CLOSE:
            self.target_xyz = self.target_xyz.copy()
            self.target_grip = GRIP_CLOSED
            if self.phase_calls >= CLOSE_CALLS:
                self._set_phase(VERIFY)
        elif self.phase == VERIFY:
            # M7: the gripper settled during CLOSE, so the measured grip
            # now says whether something blocks full closure. A missing
            # or non-finite grip reads 0.0 (see _grip), which is below the
            # threshold and therefore proceeds to LIFT -- the M6 end state.
            measured_grip = _grip(observation)
            last_attempt = self.attempt >= len(SEARCH_OFFSETS) - 1
            if measured_grip < GRIP_HELD_MAX or last_attempt or self.calls > MAX_SEARCH_CALLS:
                self._set_phase(LIFT)
            else:
                # Advance the attempt exactly once, here -- RETRY runs
                # once per call and must not advance it again.
                self.attempt += 1
                self._set_phase(RETRY)
        elif self.phase == RETRY:
            # M7: open the gripper, rise to the start height and shift to
            # the next search offset (already selected in VERIFY), then
            # descend. The step cap keeps each call's motion <= MAX_STEP;
            # the call cap keeps a stuck move from looping forever.
            self.target_grip = GRIP_OPEN
            ox, oy = self._offset_xy()
            goal = np.array([ox, oy, self.home_xyz[2]], dtype=np.float32)
            self._step_toward(goal)
            if self.phase_calls >= RETRY_MAX_CALLS or (
                abs(self.target_xyz[0] - ox) < 1e-6
                and abs(self.target_xyz[1] - oy) < 1e-6
                and abs(self.target_xyz[2] - self.home_xyz[2]) < 1e-6
            ):
                self._set_phase(DESCEND)
        elif self.phase == LIFT:
            self.target_grip = GRIP_CLOSED
            goal = self.target_xyz.copy()
            goal[2] = min(goal[2] + LIFT_STEP, self.home_xyz[2] + LIFT_HEIGHT)
            self._step_toward(goal)
            if self.target_xyz[2] >= self.home_xyz[2] + LIFT_HEIGHT - 1e-6:
                self._set_phase(HOLD)
        else:  # HOLD
            self.target_grip = GRIP_CLOSED

        action = np.concatenate(
            [self.target_xyz, self.home_quat, np.asarray([self.target_grip], dtype=np.float32)]
        )
        # M6: answer a one-element ordered action chunk, not a bare mapping.
        # The client scheduler (chunked_schedule) takes infer's answer as the
        # chunk -- a SEQUENCE of per-timestep command records -- and the docs
        # say "Session.infer returns [{...}, ...]". A bare {"action": ...}
        # dict is iterated as its keys, so TrajectoryPlayer received the
        # string "action" as a waypoint command and dict.update() raised
        # ValueError("dictionary update sequence element #0 has length 1;
        # 2 is required") -- the M5 molmo.lab_v5 fault.
        return [{"action": action.astype(np.float32)}]


class PickModel(Model):
    """No weights, no warm-up beyond construction."""

    def __init__(self) -> None:
        super().__init__(
            parameters={},
            metadata={
                "policy": "twinteleop-scripted-pick",
                "policy_version": "m7",
                # The platform client reads ee_frames from the handshake
                # metadata and compares them per key against the client
                # stack's frames (RemotePolicy._server_frames). The two
                # must be identical, so this entry is derived from the
                # same frame declaration as the change_ee_frame component
                # above -- same keys, same site, same offset -- instead of
                # a hand-written dict (M3's site-only entries differed
                # from the stack's site+offset entries and errored).
                "ee_frames": _ee_frames(),
            },
        )

    def prepare_session(self, params) -> Session:
        return PickSession()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("positronic_model_server").setLevel(logging.INFO)
    server = ModelServer(PickModel)
    server.serve([WebsocketWire(ServedHostPort("0.0.0.0", 8000))])


if __name__ == "__main__":
    main()
