"""TwinTeleop PhAIL scripted pick policy server -- M8 (wrist-camera visual servo + M7 fallback).

Speaks the Positronic policy API (protocol v3) on port 8000 with no arguments,
per the Physical AI Competition rules (competition.phail.ai/rules).

M8 (2026-12-13): M7 submission 74865c0b939777c3 (filed 2026-12-10 04:15 UTC)
FINISHED with molmo.stage_2 0.02, molmo.lab_v5 0.0, robolab.stage_2 0.0483,
robolab.lab_v5 0.0 (platform status read 2026-12-13) -- Total ~0.0163,
level with M6's 0.016. The blind offset search did not move the board: lab
tasks score 0 in both simulators and standard pick tasks succeed only when
the object sits under a tried offset. M8 adds perception on ONE new field,
``image.wrist`` -- the wire contract guarantees it for every eval target
(docs/connect-your-model.md: "Every eval target -- PhAIL and each sim --
sends ``image.exterior`` and ``image.wrist``"), so selecting it cannot hit
the M5 KeyError fault that ``robot_state.ee_wrench`` did. No ``task`` field
is selected: its row carries no such unconditional guarantee in the form
the policy needs, and the detector below is colour-agnostic anyway.

How M8 works, fallback-first:
  * PROBE: after APPROACH settles, capture the wrist image at the home
    pose, move +0.03 m in x, capture again, move +0.03 m in y, capture
    again, return home. The blob centroid's pixel shift per metre of EE
    motion gives a measured 2x2 Jacobian -- no camera calibration, mount
    geometry or sign convention is assumed; the policy measures all three.
  * SERVO: iterate EE moves ``J^-1 (image_centre - centroid)`` (clamped)
    until the blob centres under the gripper or the iteration cap hits.
    The servo point becomes attempt 0; the M7 tour then runs around it
    (+-0.06 m) and still ends at the home centre, so the worst case keeps
    M7's coverage.
  * MID-DESCENT CORRECTION: once, halfway down, re-centre with the
    Jacobian scaled by the height ratio (pixels-per-metre grows as the
    camera nears the table). Strictly gated; any doubt skips it.
  * Detection: background colour = median of the image border ring; mask
    = pixels far from it; bottom strip excluded (gripper fingers intrude
    there); largest plausible connected component wins. Any failure --
    missing image, no blob, singular Jacobian, exception -- turns vision
    off for the episode and the policy is exactly M7.
  * Everything after the first DESCEND is M7 unchanged: fixed-depth
    descent, CLOSE, VERIFY on the measured grip, RETRY tour, LIFT, HOLD,
    same clamps, same call budget.

Stated assumptions (not hidden): the grasp point projects near the wrist
image centre (the +-0.06 m tour around the servo point covers a moderate
projection offset); the object differs in colour from the tabletop border
median; the table is roughly planar so one Jacobian at home height plus
the height-ratio rescale is a usable approximation. The final-entry rule
cuts both ways: a scored M8 replaces M7's ~0.0163 even if lower, so the
gates above are deliberately conservative -- vision must prove itself in
PROBE before it may move the first attempt.

Wire contract and M1-M7 history: see git history (M7 at 802e071). The
declared stack is M7's with exactly one change: ``image.wrist`` joins the
observation selection (four fields). Stack order, explicit action args,
derived ``ee_frames`` metadata and the one-element chunk answer are
unchanged from M6/M7.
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
PROBE = "probe"        # M8: measure the pixel-per-metre Jacobian
SERVO = "servo"        # M8: centre the blob under the gripper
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
FLOOR_EPS = 1e-6         # m tolerance on the floor check (float32 drift)
LIFT_HEIGHT = 0.05       # m above the start height at the end of LIFT
GRIP_CLOSED = 0.90       # lab gripper fully closed at ~0.90 (Dec 2 mail)
GRIP_OPEN = 0.0
GRIP_HELD_MAX = 0.85     # M7: measured grip below this after CLOSE = held
MAX_STEP = 0.02          # m per call, hard cap on target motion
BOX_XY = 0.10            # m around the start pose, horizontal
BOX_Z_BELOW = 0.30       # m below the start pose
BOX_Z_ABOVE = 0.20       # m above the start pose
SEARCH_OFFSETS = [(0.0, 0.0), (0.06, 0.0), (-0.06, 0.0), (0.0, 0.06), (0.0, -0.06), (0.0, 0.0)]
MAX_SEARCH_CALLS = 300   # M7: past this, abandon the tour for the final centre attempt

# M8 vision constants.
PROBE_STEP = 0.03        # m, probe displacement per axis
PROBE_SETTLE = 3         # calls to settle at each probe pose before capture
PROBE_MAX_CALLS = 60     # abort vision past this many probe calls
SERVO_MAX_ITERS = 4
SERVO_SETTLE = 3
SERVO_STEP_MAX = 0.04    # m per servo iteration
SERVO_DONE_FRAC = 0.06   # centroid within this fraction of width of centre = done
VISION_SIZE = 128        # downscale target (short side) for detection
BLOB_DIST_MIN = 40.0     # colour distance from border-median background
BLOB_AREA_MIN = 0.003    # fraction of image pixels
BLOB_AREA_MAX = 0.25
BLOB_MEAN_DIST_MIN = 50.0
BLOB_BOTTOM_EXCLUDE = 0.15  # bottom fraction excluded (gripper fingers)
MID_DESCENT_Z = 0.12     # m below home where the one re-centring happens
MID_STEP_MAX = 0.03      # m, cap on the mid-descent correction

EE_FRAME_SITE = "gripper"
EE_FRAME_TRANSFORM = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
EE_FRAME_KEYS = ["robot_state.ee_pose", "robot_command.pose", "robot_command"]


def _ee_frames():
    return {
        key: {"site": EE_FRAME_SITE, "offset": list(EE_FRAME_TRANSFORM)}
        for key in EE_FRAME_KEYS
    }


# M8: image.wrist joins the selection. The wire contract guarantees it for
# every eval target (docs/connect-your-model.md observation table), unlike
# robot_state.ee_wrench whose conditional presence errored M4/M5.
OBSERVATION_FIELDS = {
    "robot_state.ee_pose": "robot_state.ee_pose",
    "robot_state.status": "robot_state.status",
    "grip": "grip",
    "image.wrist": "image.wrist",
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
            tgt_ee_pose_key="robot_command.pose",
            tgt_grip_key="target_grip",
            rotation_rep="quat",
        ),
    ),
)


def _pose(observation):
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


def _downscale(img):
    """Block-mean downscale so the short side is ~VISION_SIZE. Returns
    (small float32 HxWx3, scale) where original_px = small_px * scale."""
    h, w = img.shape[0], img.shape[1]
    factor = max(1, min(h, w) // VISION_SIZE)
    if factor == 1:
        return img.astype(np.float32), 1.0
    hh, ww = (h // factor) * factor, (w // factor) * factor
    small = img[:hh, :ww].astype(np.float32).reshape(hh // factor, factor, ww // factor, factor, 3)
    return small.mean(axis=(1, 3)), float(factor)


def _blob_centroid(image):
    """Largest plausible non-background blob in a wrist image.

    Returns (cx, cy, width, height) in original pixels, or None. Colour-
    agnostic: background = median colour of the border ring; the bottom
    strip (gripper fingers) is excluded. Never raises."""
    try:
        img = np.asarray(image)
        if img.ndim == 4:  # (T, H, W, 3) stack: take the last frame
            img = img[-1]
        if img.ndim != 3 or img.shape[2] != 3 or img.shape[0] < 16 or img.shape[1] < 16:
            return None
        height, width = img.shape[0], img.shape[1]
        small, scale = _downscale(img)
        sh, sw = small.shape[0], small.shape[1]
        ring = max(2, int(0.08 * min(sh, sw)))
        border = np.concatenate(
            [
                small[:ring].reshape(-1, 3),
                small[-ring:].reshape(-1, 3),
                small[:, :ring].reshape(-1, 3),
                small[:, -ring:].reshape(-1, 3),
            ]
        )
        bg = np.median(border, axis=0)
        dist = np.sqrt(((small - bg) ** 2).sum(axis=2))
        mask = dist > BLOB_DIST_MIN
        mask[int(sh * (1.0 - BLOB_BOTTOM_EXCLUDE)) :, :] = False
        if mask.sum() < BLOB_AREA_MIN * sh * sw:
            return None
        # Connected components (4-neighbour BFS on the small mask).
        labels = np.zeros((sh, sw), dtype=np.int32)
        best = None  # (area, sum_x, sum_y, sum_dist)
        current = 0
        for sy in range(sh):
            for sx in range(sw):
                if not mask[sy, sx] or labels[sy, sx]:
                    continue
                current += 1
                stack = [(sy, sx)]
                labels[sy, sx] = current
                area = 0
                sum_x = sum_y = 0.0
                sum_d = 0.0
                while stack:
                    y, x = stack.pop()
                    area += 1
                    sum_x += x
                    sum_y += y
                    sum_d += float(dist[y, x])
                    for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                        if 0 <= ny < sh and 0 <= nx < sw and mask[ny, nx] and not labels[ny, nx]:
                            labels[ny, nx] = current
                            stack.append((ny, nx))
                frac = area / float(sh * sw)
                if BLOB_AREA_MIN <= frac <= BLOB_AREA_MAX and sum_d / area >= BLOB_MEAN_DIST_MIN:
                    if best is None or area > best[0]:
                        best = (area, sum_x, sum_y, sum_d)
        if best is None:
            return None
        area, sum_x, sum_y, _ = best
        cx = (sum_x / area + 0.5) * scale
        cy = (sum_y / area + 0.5) * scale
        return float(cx), float(cy), float(width), float(height)
    except Exception:
        return None


class PickSession(Session):
    """One episode: M8 visual-servo pick with the full M7 tour as fallback."""

    def __init__(self) -> None:
        super().__init__(CLIENT_STACK, max_in_flight=1)
        self.calls = 0
        self.phase = APPROACH
        self.phase_calls = 0
        self.home_xyz = None
        self.home_quat = None
        self.target_xyz = None
        self.target_grip = GRIP_OPEN
        self.attempt = 0
        self.offsets = list(SEARCH_OFFSETS)
        # M8 vision state.
        self.vision_ok = None       # None = undecided, True/False after PROBE
        self.probe_step = 0         # 0 home, 1 +x, 2 +y, 3 return home
        self.probe_settle = 0
        self.centroids = {}         # step -> (cx, cy, w, h)
        self.jac_inv = None         # 2x2, metres per pixel
        self.servo_offset = np.zeros(2, dtype=np.float32)  # dx, dy from home
        self.servo_iters = 0
        self.servo_settle = 0
        self.servo_moving = False
        self.mid_corrected = False

    def _offset_xy(self):
        dx, dy = self.offsets[self.attempt]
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

    def _at_goal(self, goal_xyz):
        return bool(np.all(np.abs(self.target_xyz - goal_xyz) < 1e-6))

    def _vision_off(self):
        """Abandon vision for this episode: exact M7 behaviour."""
        self.vision_ok = False
        self.offsets = list(SEARCH_OFFSETS)
        self.attempt = 0
        self._set_phase(DESCEND)

    def _probe_goal(self):
        dx, dy = [(0.0, 0.0), (PROBE_STEP, 0.0), (0.0, PROBE_STEP), (0.0, 0.0)][self.probe_step]
        return np.array(
            [self.home_xyz[0] + dx, self.home_xyz[1] + dy, self.home_xyz[2]], dtype=np.float32
        )

    def _finish_probe(self):
        c0 = self.centroids.get(0)
        cx = self.centroids.get(1)
        cy = self.centroids.get(2)
        if c0 is None or cx is None or cy is None:
            self._vision_off()
            return
        jx = (np.array(cx[:2]) - np.array(c0[:2])) / PROBE_STEP  # px per m, EE +x
        jy = (np.array(cy[:2]) - np.array(c0[:2])) / PROBE_STEP  # px per m, EE +y
        jac = np.column_stack([jx, jy])  # centroid_px = jac @ ee_xy + b
        det = float(np.linalg.det(jac))
        scale = float(np.linalg.norm(jac))
        if not np.isfinite(det) or scale < 50.0 or abs(det) < 0.05 * scale * scale:
            # Blob did not move measurably with the EE (background clutter
            # or a degenerate view): vision cannot servo, fall back.
            self._vision_off()
            return
        self.jac_inv = np.linalg.inv(jac)
        self.vision_ok = True
        self.servo_offset = np.zeros(2, dtype=np.float32)
        self.servo_iters = 0
        self.servo_moving = False
        self._set_phase(SERVO)

    def _finish_servo(self):
        sx, sy = float(self.servo_offset[0]), float(self.servo_offset[1])
        lim = BOX_XY - 0.01
        tour = [(sx, sy), (sx + 0.06, sy), (sx - 0.06, sy), (sx, sy + 0.06), (sx, sy - 0.06), (0.0, 0.0)]
        self.offsets = [
            (min(max(dx, -lim), lim), min(max(dy, -lim), lim)) for dx, dy in tour
        ]
        self.attempt = 0
        self._set_phase(DESCEND)

    def infer(self, observation):
        self.calls += 1
        self.phase_calls += 1
        if self.home_xyz is None and not self._latch_home(observation):
            raise RuntimeError(
                "no robot_state.ee_pose in observation; ee_frames stated but pose missing"
            )

        pose = _pose(observation)
        measured_xyz = pose[0] if pose is not None else self.target_xyz
        status = observation.get("robot_state.status")
        faulted = status is not None and int(status) == 3

        if faulted:
            pass
        elif self.phase == APPROACH:
            self.target_xyz = self.home_xyz.copy()
            self.target_grip = GRIP_OPEN
            if self.phase_calls >= APPROACH_CALLS:
                self.probe_step = 0
                self.probe_settle = 0
                self._set_phase(PROBE)
        elif self.phase == PROBE:
            self.target_grip = GRIP_OPEN
            if self.phase_calls > PROBE_MAX_CALLS:
                self._vision_off()
            else:
                goal = self._probe_goal()
                self._step_toward(goal)
                if self._at_goal(goal):
                    self.probe_settle += 1
                    if self.probe_settle >= PROBE_SETTLE:
                        self.probe_settle = 0
                        if self.probe_step < 3:
                            found = _blob_centroid(observation.get("image.wrist"))
                            if found is None:
                                self._vision_off()
                            else:
                                self.centroids[self.probe_step] = found
                                self.probe_step += 1
                        else:
                            self._finish_probe()
                else:
                    self.probe_settle = 0
        elif self.phase == SERVO:
            self.target_grip = GRIP_OPEN
            goal = np.array(
                [
                    self.home_xyz[0] + self.servo_offset[0],
                    self.home_xyz[1] + self.servo_offset[1],
                    self.home_xyz[2],
                ],
                dtype=np.float32,
            )
            self._step_toward(goal)
            if self._at_goal(goal):
                self.servo_settle += 1
                if self.servo_settle >= SERVO_SETTLE:
                    self.servo_settle = 0
                    found = _blob_centroid(observation.get("image.wrist"))
                    if found is None:
                        # Lost the blob: keep the current offset if we
                        # already moved toward it, else plain M7.
                        if self.servo_iters == 0:
                            self._vision_off()
                        else:
                            self._finish_servo()
                    else:
                        cx, cy, w, h = found
                        err = np.array([w / 2.0 - cx, h / 2.0 - cy])
                        if np.linalg.norm(err) < SERVO_DONE_FRAC * w or self.servo_iters >= SERVO_MAX_ITERS:
                            self._finish_servo()
                        else:
                            move = self.jac_inv @ err
                            norm = float(np.linalg.norm(move))
                            if norm > SERVO_STEP_MAX:
                                move = move * (SERVO_STEP_MAX / norm)
                            lim = BOX_XY - 0.01
                            self.servo_offset = np.clip(
                                self.servo_offset + move.astype(np.float32), -lim, lim
                            )
                            self.servo_iters += 1
            else:
                self.servo_settle = 0
        elif self.phase == DESCEND:
            self.target_grip = GRIP_OPEN
            # M8: one gated re-centring halfway down, on the first attempt
            # only. Pixels-per-metre scales with 1/height above the table;
            # the floor (home - DESCEND_MAX) approximates the table.
            if (
                self.vision_ok
                and not self.mid_corrected
                and self.attempt == 0
                and measured_xyz[2] <= self.home_xyz[2] - MID_DESCENT_Z
            ):
                self.mid_corrected = True
                found = _blob_centroid(observation.get("image.wrist"))
                if found is not None:
                    cx, cy, w, h = found
                    err = np.array([w / 2.0 - cx, h / 2.0 - cy])
                    if np.linalg.norm(err) >= SERVO_DONE_FRAC * w:
                        scale = DESCEND_MAX / max(DESCEND_MAX - MID_DESCENT_Z, 0.05)
                        move = (self.jac_inv / scale) @ err
                        norm = float(np.linalg.norm(move))
                        if norm > MID_STEP_MAX:
                            move = move * (MID_STEP_MAX / norm)
                        lim = BOX_XY - 0.01
                        dx, dy = self.offsets[0]
                        self.offsets[0] = (
                            float(min(max(dx + move[0], -lim), lim)),
                            float(min(max(dy + move[1], -lim), lim)),
                        )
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
            measured_grip = _grip(observation)
            last_attempt = self.attempt >= len(self.offsets) - 1
            if measured_grip < GRIP_HELD_MAX or last_attempt or self.calls > MAX_SEARCH_CALLS:
                self._set_phase(LIFT)
            else:
                self.attempt += 1
                self._set_phase(RETRY)
        elif self.phase == RETRY:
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
        return [{"action": action.astype(np.float32)}]


class PickModel(Model):
    """No weights, no warm-up beyond construction."""

    def __init__(self) -> None:
        super().__init__(
            parameters={},
            metadata={
                "policy": "twinteleop-scripted-pick",
                "policy_version": "m8",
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
