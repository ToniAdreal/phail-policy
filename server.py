"""TwinTeleop PhAIL scripted pick policy server -- M3 (Cartesian blind pick).

Speaks the Positronic policy API (protocol v3) on port 8000 with no arguments,
per the Physical AI Competition rules (competition.phail.ai/rules):

* one Docker image for amd64; the server starts with no arguments; no network
  at run time; submitted with ``positronic eval run`` pinned by digest.
* per call the policy gets the wrist camera, the two shoulder cameras, the
  robot state (end-effector pose, joint angles, joint speeds), the gripper and
  the task in words; it answers with arm commands + gripper target within 15 s.

Wire contract pinned from the official Positronic sources (read as text,
2026-12-09, no package installed for this round):
``docs/connect-your-model.md`` (wire format, observation/action tables),
``positronic/policy/codecs/README.md`` (codec catalog) and
``positronic/policy/codecs/{action,base,geometry}.py`` (wire names, versions,
args), plus ``positronic_model_server`` 0.3.5 ``server.py`` (handshake meta).
* ``Model`` / ``Session`` / ``ModelServer`` + ``WebsocketWire`` /
  ``ServedHostPort`` from ``positronic_model_server`` 0.3.5 (installed).
* Declared stack (all names/versions resolve in the 0.4.13 client registry):
  - ``change_ee_frame`` v2 (site ``gripper``, identity transform): states
    ``ee_frames`` for ``robot_state.ee_pose`` / ``robot_command.pose`` /
    ``robot_command``.
  - ``absolute_position_action`` v1 (``tgt_ee_pose_key`` =
    ``robot_command.pose``, ``tgt_grip_key`` = ``target_grip``,
    ``rotation_rep`` = quat, declared explicitly): decodes the server's
    ``action`` answer, an 8-D float32 vector [x, y, z, qw, qx, qy, qz, grip],
    into a ``CartesianPosition`` command + ``target_grip``. (Codec base
    ``WIRE_VERSION`` is 1.)
  - ``chunked_schedule`` v2 (fps=20): paces inference calls.
* Model metadata states ``ee_frames`` explicitly (see M3 note below): the
  platform client reads the frame from the handshake metadata, and the
  lightweight model server never copies the declared stack's frame meta
  into it, so a server that only declares ``change_ee_frame`` still gets
  no ``robot_state.ee_pose``.
* Observation keys: ``robot_state.ee_pose`` (7,) x, y, z, qw, qx, qy, qz
  (quaternion wxyz, grip point, rig frame); ``robot_state.q`` (7,);
  ``robot_state.dq``; ``robot_state.ee_wrench`` (6,) fx, fy, fz, tx, ty, tz;
  ``grip`` scalar in [0, 1]; ``image.wrist`` / ``image.exterior`` /
  ``image.exterior_2``; ``task`` (words).
* Result: ``{'action': np.float32[8]}``. Grip is a closure scalar in [0, 1].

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
  The pick phases (APPROACH/DESCEND/CLOSE/LIFT/HOLD) are unchanged.

M2 policy: BLIND CARTESIAN PICK. It is honest about what it does not know:
no perception runs on this server, so the object position is unknown and the
arm descends vertically from wherever the episode starts it, closes the
gripper, and lifts. It scores only when the task object sits under the start
pose. Phases, driven by the live ``ee_pose`` and ``ee_wrench``:
  APPROACH: hold the start pose ~1 s (20 calls) so the arm settles.
  DESCEND: step the target down 0.01 m/call, keeping x/y/quaternion at the
    start pose, until contact (wrench force norm > 10 N) or the floor
    (start_z - 0.25 m).
  CLOSE: hold position, grip -> 0.90 (lab gripper fully closed ~0.90, per the
    Dec 2 organiser mail), for 10 calls.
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
from positronic_model_server.spec import component, sequence
from positronic_model_server.websocket_wire import WebsocketWire

NUM_JOINTS = 7

# Phases of one episode.
APPROACH = "approach"
DESCEND = "descend"
CLOSE = "close"
LIFT = "lift"
HOLD = "hold"

APPROACH_CALLS = 20      # ~1 s at the 20 fps chunked schedule
CLOSE_CALLS = 10         # ~0.5 s to let the gripper finish closing
DESCEND_STEP = 0.01      # m per call (0.20 m/s at 20 fps)
LIFT_STEP = 0.01         # m per call
DESCEND_MAX = 0.25       # m below the start height, hard floor
LIFT_HEIGHT = 0.05       # m above the start height at the end of LIFT
CONTACT_FORCE_N = 10.0   # |wrench force| above this counts as contact
GRIP_CLOSED = 0.90       # lab gripper fully closed at ~0.90 (Dec 2 mail)
GRIP_OPEN = 0.0
MAX_STEP = 0.02          # m per call, hard cap on target motion
BOX_XY = 0.10            # m around the start pose, horizontal
BOX_Z_BELOW = 0.30       # m below the start pose
BOX_Z_ABOVE = 0.20       # m above the start pose

CLIENT_STACK = sequence(
    component(
        "change_ee_frame",
        version=2,
        site="gripper",
        transform=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        keys=["robot_state.ee_pose", "robot_command.pose", "robot_command"],
    ),
    component(
        "absolute_position_action",
        version=1,
        # Declared explicitly: the platform client builds this codec from
        # the declared args and its version requires both keys (no
        # defaults). Canonical values from positronic.keys.
        tgt_ee_pose_key="robot_command.pose",
        tgt_grip_key="target_grip",
        rotation_rep="quat",
    ),
    component("chunked_schedule", version=2, fps=20),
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


def _force_norm(observation):
    """Norm of the EE wrench force (N), or 0.0 when the key is absent."""
    raw = observation.get("robot_state.ee_wrench")
    if raw is None:
        return 0.0
    try:
        wrench = np.asarray(raw, dtype=np.float32).reshape(6)
    except (ValueError, TypeError):
        return 0.0
    if not np.all(np.isfinite(wrench)):
        return 0.0
    return float(np.linalg.norm(wrench[:3]))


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
            contact = _force_norm(observation) > CONTACT_FORCE_N
            floor = self.home_xyz[2] - DESCEND_MAX
            if contact or measured_xyz[2] <= floor:
                self._set_phase(CLOSE)
            else:
                goal = self.target_xyz.copy()
                goal[2] = max(goal[2] - DESCEND_STEP, floor)
                self._step_toward(goal)
        elif self.phase == CLOSE:
            self.target_xyz = self.target_xyz.copy()
            self.target_grip = GRIP_CLOSED
            if self.phase_calls >= CLOSE_CALLS:
                self._set_phase(LIFT)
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
        return {"action": action.astype(np.float32)}


class PickModel(Model):
    """No weights, no warm-up beyond construction."""

    def __init__(self) -> None:
        super().__init__(
            parameters={},
            metadata={
                "policy": "twinteleop-scripted-pick",
                "policy_version": "m3",
                # The platform client reads ee_frames from the handshake
                # metadata: the lightweight model server puts model.metadata
                # verbatim into the handshake meta and never copies the
                # declared stack's frame meta into it. Without this entry
                # the rig sends no robot_state.ee_pose (M2 fault 2).
                # Site must be "gripper"; no offset means the grip point
                # as the rig reports it.
                "ee_frames": {
                    "robot_state.ee_pose": {"site": "gripper"},
                    "robot_command.pose": {"site": "gripper"},
                },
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
