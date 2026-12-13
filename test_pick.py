"""Local wire test for the PhAIL scripted pick policy server (M7).

No simulator, no GPU, no network: starts the server in-process on an
ephemeral port and drives it with the raw WebSocket client wire from
``positronic-wire`` (same pattern as the ``positronic-model-server`` package's
own ``tests/test_model_server.py``).

The test simulates a perfectly tracking arm: each observation reports the
previously commanded target as the measured end-effector pose. That tests
the POLICY LOGIC (phase machine, step caps, gripper timing, safety clamps),
not the robot or the simulator; a real score still needs the practice eval.
The simulated gripper reports a MEASURED grip: commanding close (0.90) with
an object under the jaws reads 0.60 (the object blocks full closure), while
an empty close reads 0.90 -- the M7 VERIFY signal. An echo-mode drive
(measured grip = commanded grip) models a client that echoes the command
instead of measuring the gripper.

Checks:
1. handshake reaches READY on protocol v3 and the handshake meta carries the
   declared client stack (change_ee_frame v2, chunked_schedule v2,
   select_observation_fields v1 in parallel with absolute_position_action v1
   AFTER the schedule, so the codecs wrap the infer call);
2. APPROACH holds the start pose with the gripper open for 20 calls;
3. DESCEND lowers z by exactly 0.01 m/call, keeps x/y/quaternion, grip open,
   and runs all the way to the floor (start_z - 0.25 m): M5 has no
   wrench-force contact stop, because the MolmoSpaces client sends no
   ``robot_state.ee_wrench``;
4. CLOSE holds position with grip 0.90 for 10 calls, then VERIFY reads the
   measured grip (0.60 with an object under the jaws) and proceeds to LIFT;
5. LIFT raises z by 0.01 m/call to start_z + 0.05 with grip held 0.90, then
   HOLD keeps the lifted pose;
6. a faulted arm (status 3) holds its target, and DESCEND never goes below
   the floor;
7. every answer is a one-element chunk whose action is 8-D float32
   [x, y, z, qw, qx, qy, qz, grip], finite, grip in [0, 1], served within
   15 s;
8. two parallel sessions keep independent state (different start poses);
9. an observation with no ee_pose fails loudly (error message, no wild
   Cartesian target) and a clean end_session handshake and server shutdown;
10. (M5) the declared action args are explicit (tgt_ee_pose_key,
    tgt_grip_key, rotation_rep), the handshake metadata states ee_frames
    derived from the same frame declaration as the stack (all three stack
    keys, site gripper, identity offset -- the M3 site-only entries differed
    from the stack's site+offset entries and errored), and the stack carries
    select_observation_fields in parallel with the action codec with exactly
    the mapping the policy reads -- three fields, no ee_wrench (the M4
    submission errored on KeyError('robot_state.ee_wrench') because the
    MolmoSpaces client sends no such key);
11. (M5) the declared stack builds as the platform client builds it: each
    codec from its spec args (``Codec.from_spec_args``). Skipped when the
    ``positronic`` package is not installed (local venv); the CI workflow
    installs positronic 0.4.13, so it runs there.
12. (M5) the whole declared stack builds via ``positronic.policy.spec.
    from_spec`` -- the function the platform client itself calls -- and the
    platform's own metadata check (``RemotePolicy._server_frames``) passes
    on the handshake metadata against the built stack's frames. Skipped
    without the ``positronic`` package.
13. (M5) a full pick runs on a MINIMAL observation carrying only the three
    fields the observation codec selects (ee_pose, status, grip) -- no
    ee_wrench anywhere: the policy must not depend on any field a client
    will not send.
14. (M5) ``SelectObservationFields`` built from the declared mapping encodes
    a full raw rig observation to exactly the four selected fields,
    identity keys. Skipped without the ``positronic`` package.
15. (M6) the declared stack, built from its SERIALIZED form exactly as the
    platform client builds it (``from_spec`` on the handshake meta) and
    driven end-to-end through ``ExecutionRuntime`` with the real
    ``PickSession.infer`` as the server, runs a full pick on minimal
    observations and yields typed ``CartesianPosition`` robot commands at
    every step -- the path that errored the M5 submission
    (``ValueError: dictionary update sequence element #0 has length 1; 2
    is required`` from ``TrajectoryPlayer``, because the server answered a
    bare dict instead of a chunk). Skipped without the ``positronic``
    package. (M7: the drive uses echo grip, so the policy runs the full
    offset tour before the final centre attempt; the loop is long enough
    for all six attempts.)
16. (M7) the grasp-verified offset search, on minimal observations:
    (a) object under the start pose: one attempt, VERIFY reads the blocked
    grip (0.60) and LIFT starts immediately after the single VERIFY call;
    (b) object at +0.06 m in x: the centre attempt reads an empty close
    (0.90), RETRY moves to +0.06, the second attempt reads 0.60 and LIFT
    holds the object at x = start_x + 0.06;
    (c) no object anywhere, echo grip: the tour visits +0.06 and -0.06 in
    x and ends back at the centre with the M6 end state (lifted pose,
    grip 0.90).

Run: ``python test_pick.py`` (exit 0 = pass). Needs the venv in this dir:
``python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt``.
"""

import sys
import threading

import numpy as np
from positronic_model_server import keys, protocol, serialization, server_wire
from positronic_model_server.server import ModelServer
from positronic_model_server.websocket_wire import WebsocketWire
from positronic_wire import wire
from positronic_wire.websocket import WebsocketClientWire

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from server import OBSERVATION_FIELDS, PickModel  # noqa: E402

HOME = np.array([0.40, 0.00, 0.35, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)

EXPECTED_EE_FRAMES = {
    "robot_state.ee_pose": {"site": "gripper", "offset": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]},
    "robot_command.pose": {"site": "gripper", "offset": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]},
    "robot_command": {"site": "gripper", "offset": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]},
}


def _table_image():
    """A uniform tabletop wrist image: no blob, so M8 vision turns itself
    off in PROBE and the policy is exactly M7."""
    return np.full((64, 64, 3), 120, dtype=np.uint8)


def _synthetic_observation(pose, grip=0.0, status=0):
    """A raw rig observation as the client would send it -- deliberately
    WITHOUT robot_state.ee_wrench: the MolmoSpaces client sends no such
    key, and the M5 policy must never depend on it."""
    return {
        "task": "Pick up the cup",
        "robot_state.q": np.zeros(7, dtype=np.float32),
        "robot_state.dq": np.zeros(7, dtype=np.float32),
        "robot_state.ee_pose": np.asarray(pose, dtype=np.float32),
        "robot_state.status": np.int64(status),
        "grip": np.float32(grip),
        "image.wrist": _table_image(),
        "image.exterior": np.zeros((2, 2, 3), dtype=np.uint8),
        "image.exterior_2": np.zeros((2, 2, 3), dtype=np.uint8),
    }


def _minimal_observation(pose, grip=0.0, status=0):
    """Exactly what the client sends after the observation codec selects:
    only the four fields in OBSERVATION_FIELDS, identity keys."""
    return {
        "robot_state.ee_pose": np.asarray(pose, dtype=np.float32),
        "robot_state.status": np.int64(status),
        "grip": np.float32(grip),
        "image.wrist": _table_image(),
    }


def _sim_grip_for(cmd_grip, xyz, object_xy, echo=False):
    """Measured gripper position for the simulated rig. Commanding open
    reads 0.0. Commanding close (0.90) with an object within 0.02 m of the
    jaws reads 0.60 -- the object blocks full closure -- while an empty
    close reads 0.90. That difference is the M7 VERIFY signal. With
    echo=True the measured grip just echoes the commanded grip, modelling
    a client that reports the command instead of measuring the gripper."""
    if echo:
        return float(cmd_grip)
    if cmd_grip <= 0.0:
        return 0.0
    if object_xy is not None and abs(xyz[0] - object_xy[0]) <= 0.02 and abs(xyz[1] - object_xy[1]) <= 0.02:
        return 0.60
    return 0.90


class Peer:
    def __init__(self, connection):
        self.connection = connection
        while True:
            message = serialization.deserialise(self.connection.recv(timeout=5))
            if protocol.ERROR in message:
                raise RuntimeError(message[protocol.ERROR])
            if message[protocol.STATUS] == protocol.ServerStatus.READY:
                assert message[protocol.PROTOCOL_VERSION] == protocol.ProtocolVersion.V3
                self.session_id = message[protocol.SESSION_ID]
                self.meta = message[protocol.META]
                self.max_in_flight = message[protocol.MAX_IN_FLIGHT]
                return
            assert message[protocol.STATUS] == protocol.ServerStatus.WAITING

    def infer(self, observation):
        self.connection.send(
            serialization.serialise({protocol.SESSION_ID: self.session_id, protocol.OBSERVATION: observation})
        )
        return serialization.deserialise(self.connection.recv(timeout=5))

    def close(self):
        message = {protocol.SESSION_ID: self.session_id, protocol.END_SESSION: True}
        self.connection.send(serialization.serialise(message))
        assert serialization.deserialise(self.connection.recv(timeout=5)) == message
        self.connection.close()


def _run(server, transport, ready, errors):
    try:
        server.serve([transport], ready.set)
    except BaseException as error:  # noqa: BLE001
        errors.append(error)


def _action(answer):
    assert protocol.ERROR not in answer, answer
    result = answer[protocol.RESULT]
    # M6: the server answers a one-element ordered action chunk.
    assert isinstance(result, list) and len(result) == 1, result
    action = np.asarray(result[0]["action"], dtype=np.float32)
    assert action.shape == (8,), action.shape
    assert np.all(np.isfinite(action)), action
    assert 0.0 <= action[7] <= 1.0, action
    assert answer[protocol.TIMING]["served_ms"] < 15_000, answer[protocol.TIMING]
    return action


def main():
    transport = WebsocketWire(server_wire.ServedHostPort("127.0.0.1", 0))
    server = ModelServer(PickModel)
    ready = threading.Event()
    errors = []
    thread = threading.Thread(
        target=lambda: _run(server, transport, ready, errors),
        daemon=True,
    )
    thread.start()
    assert ready.wait(10), f"server did not become ready: {errors}"
    address = transport.served_address
    client_wire = WebsocketClientWire()

    def connect():
        return client_wire.dial(
            wire.HostPortAddress(address.host, address.port, wire.SESSION_PATH, ""),
            headers=None,
            open_timeout=5,
        )

    # 1. Handshake + declared stack.
    first = Peer(connect())
    stack = first.meta[keys.LOCAL_STACK]
    parts = stack["seq"]
    assert parts[0]["name"] == "change_ee_frame" and parts[0]["version"] == 2, parts[0]
    assert parts[1]["name"] == "chunked_schedule" and parts[1]["version"] == 2, parts[1]
    assert set(parts[2].keys()) == {"par"}, parts[2]
    par = parts[2]["par"]
    par_by_name = {node["name"]: node for node in par}
    assert set(par_by_name) == {"select_observation_fields", "absolute_position_action"}, par_by_name
    assert par_by_name["select_observation_fields"]["version"] == 1, par_by_name
    assert par_by_name["absolute_position_action"]["version"] == 1, par_by_name
    assert first.max_in_flight == 1
    print("handshake OK: protocol v3, stack change_ee_frame v2 + chunked_schedule v2 + "
          "par(select_observation_fields v1, absolute_position_action v1)")

    # 10. (M5) The declared action args are explicit, the handshake metadata
    # states ee_frames derived from the stack's own frame declaration, and
    # the observation codec selects exactly the policy's fields.
    action_args = par_by_name["absolute_position_action"]["args"]
    assert action_args["tgt_ee_pose_key"] == "robot_command.pose", action_args
    assert action_args["tgt_grip_key"] == "target_grip", action_args
    assert action_args["rotation_rep"] == "quat", action_args
    ee_frames = first.meta.get("ee_frames")
    assert ee_frames == EXPECTED_EE_FRAMES, ee_frames
    select_args = par_by_name["select_observation_fields"]["args"]
    assert select_args["mapping"] == OBSERVATION_FIELDS, select_args
    assert set(OBSERVATION_FIELDS) == {
        "robot_state.ee_pose", "robot_state.status", "grip", "image.wrist",
    }, OBSERVATION_FIELDS
    assert "robot_state.ee_wrench" not in OBSERVATION_FIELDS, OBSERVATION_FIELDS
    print("declaration OK: action args explicit, ee_frames derived with offsets, "
          "observation codec selects exactly the policy's four fields (no wrench)")

    # 11. (M5) The declared stack builds as the platform client builds it:
    # each codec from its spec args. Skipped when the positronic package
    # is not installed (local venv); CI installs positronic 0.4.13.
    try:
        from positronic.policy.codecs import AbsolutePositionAction, ChangeEEFrame
    except ImportError:
        print("client-stack construction check SKIPPED: positronic package not installed")
    else:
        apa = AbsolutePositionAction.from_spec_args(**par_by_name["absolute_position_action"]["args"])
        assert apa.tgt_ee_pose_key == "robot_command.pose", apa.tgt_ee_pose_key
        assert apa.tgt_grip_key == "target_grip", apa.tgt_grip_key
        cef = ChangeEEFrame.from_spec_args(**parts[0]["args"])
        assert cef.meta["ee_frames"] == EXPECTED_EE_FRAMES, cef.meta
        assert cef.meta["ee_frames"] == ee_frames, (cef.meta, ee_frames)
        print("client-stack construction OK: AbsolutePositionAction + ChangeEEFrame build from the declaration, "
              "codec meta ee_frames identical to handshake metadata")

    # 12. (M5) The whole declared stack builds via from_spec -- the function
    # the platform client itself calls -- and the platform's own metadata
    # check passes on the handshake metadata against the built stack.
    try:
        from positronic.policy.remote import _server_frames
        from positronic.policy.spec import from_spec
    except ImportError:
        print("full-stack build + metadata check SKIPPED: positronic package not installed")
    else:
        built = from_spec(first.meta[keys.LOCAL_STACK])
        stack_meta = dict(built.meta())
        from positronic.drivers.roboarm import keys as roboarm_keys
        stack_frames = stack_meta.pop(roboarm_keys.EE_FRAMES, {})
        assert stack_frames == EXPECTED_EE_FRAMES, stack_frames
        merged = _server_frames(first.meta.get("ee_frames", {}), stack_frames)
        assert merged == EXPECTED_EE_FRAMES, merged
        print("full-stack build OK: from_spec builds the declared stack, "
              "_server_frames passes, merged frames identical")

    # 14. (M5) The declared observation codec encodes a full raw rig
    # observation to exactly the four selected fields, identity keys.
    try:
        from positronic.policy.codecs import SelectObservationFields
    except ImportError:
        print("observation-codec encode check SKIPPED: positronic package not installed")
    else:
        codec = SelectObservationFields.from_spec_args(**select_args)
        encoded = codec.encode(_synthetic_observation(HOME))
        assert set(encoded) == set(OBSERVATION_FIELDS), encoded
        for name in OBSERVATION_FIELDS:
            np.testing.assert_array_equal(encoded[name], _synthetic_observation(HOME)[name])
        print("observation-codec encode OK: full raw observation -> exactly the four selected fields")

    # 15. (M6) The declared stack, built from its SERIALIZED form exactly as
    # the platform client builds it and driven end-to-end through
    # ExecutionRuntime with the real PickSession.infer as the server, runs a
    # full pick on minimal observations and yields typed CartesianPosition
    # robot commands at every step. This is the path that errored the M5
    # submission (TrajectoryPlayer ValueError: the server answered a bare
    # dict instead of a chunk, so the player received the string "action"
    # as a waypoint command). Skipped without the positronic package.
    try:
        import json as _json
        import time as _time

        from positronic.drivers.roboarm import command as _command
        from positronic.policy.executor import ExecutionRuntime as _ExecRuntime
        from positronic.policy.executor import Executor as _Executor
        from positronic.policy.spec import from_spec as _from_spec

        from server import PickSession as _PickSession
    except ImportError:
        print("serialized-declaration end-to-end check SKIPPED: positronic package not installed")
    else:
        _spec = _json.loads(_json.dumps(first.meta[keys.LOCAL_STACK]))
        _stack = _from_spec(_spec)
        _clock = [0]
        try:
            # Current client (0.4.13, as CI installs): the charge argument
            # takes an InferenceCharge.
            from positronic.eval import InferenceCharge as _Charge

            _executor = _Executor(lambda: _clock[0], simulated=True, charge=_Charge.NONE, max_in_flight=1)
        except (ImportError, TypeError):
            # Older client (e.g. the MolmoSpaces 0.4.6-era stack, which has
            # no InferenceCharge): the charge argument is spelled
            # charge_inference_time.
            _executor = _Executor(lambda: _clock[0], simulated=True, charge_inference_time=False, max_in_flight=1)
        _execution = _ExecRuntime(_executor, max_in_flight=1)
        _session = _PickSession()
        _stack_run = _execution.start(_stack, lambda obs: _session.infer(obs))
        _measured = HOME.copy()
        _grip = 0.0
        _phases = []
        try:
            # M7: echo grip runs the full six-attempt offset tour before
            # the final centre attempt, so the loop must cover ~340 calls
            # at roughly two steps per call.
            for _i in range(900):
                _clock[0] += 50_000_000  # 50 ms per step at 20 fps
                _step = _stack_run.send(_minimal_observation(_measured, grip=_grip))
                _time.sleep(0.002)  # let the infer worker finish
                _cmds = _step.commands
                if not _cmds:
                    continue
                assert isinstance(_cmds.get("robot_command"), _command.CartesianPosition), (
                    f"step {_i}: robot_command is {type(_cmds.get('robot_command')).__name__}, "
                    f"keys={sorted(_cmds)}")
                _measured = np.asarray(_cmds["robot_command"].pose.as_vector("quat"), dtype=np.float32)
                _grip = float(_cmds.get("target_grip", _grip))
                _phases.append((_i, round(float(_measured[2]), 3), round(_grip, 2)))
        finally:
            _stack_run.close()
            _execution.close()
            _executor.close()
        # Commands land on roughly every other step: a one-action chunk
        # covers one 50 ms period, and the async infer round trip means the
        # next chunk is ready on the following step. The pick still
        # completes; what matters is that commanded steps are plentiful and
        # the phases progress.
        assert len(_phases) >= 80, f"too few commanded steps: {len(_phases)}"
        # The pick must actually progress: descend to the floor, close the
        # gripper, lift back above the start height with grip held closed.
        _zs = [z for _, z, _ in _phases]
        assert min(_zs) <= HOME[2] - 0.25 + 1e-6, _phases[::20]
        assert _phases[-1][1] >= HOME[2] + 0.05 - 1e-6, _phases[::20]
        assert _phases[-1][2] == 0.90, _phases[::20]
        print("serialized-declaration end-to-end OK: full pick through the client stack, "
              "typed CartesianPosition commands at every step")

    # Drive the episode with perfect tracking: measured pose = last target,
    # measured grip from the gripper model with an object under the start
    # pose (M7: VERIFY must read the blocked grip, 0.60, and lift at once).
    measured = HOME.copy()
    grip = 0.0
    object_xy = (float(HOME[0]), float(HOME[1]))

    def call(status=0):
        nonlocal measured, grip
        answer = first.infer(_synthetic_observation(measured, grip=grip, status=status))
        action = _action(answer)
        measured = action[:7].copy()
        grip = _sim_grip_for(float(action[7]), measured, object_xy)
        return action

    # 2. APPROACH: 20 calls holding the start pose, gripper open.
    for i in range(20):
        action = call()
        np.testing.assert_allclose(action[:7], HOME, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
    print("approach OK: 20 calls holding start pose, grip open")

    # M8 PROBE on a blob-free wrist image: 3 settle calls holding home,
    # then vision turns itself off and DESCEND (M7) begins.
    for i in range(3):
        action = call()
        np.testing.assert_allclose(action[:7], HOME, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
    print("probe fallback OK: no blob in wrist image, vision off, M7 path")

    # 3. DESCEND: 0.01 m/call down, x/y/quaternion fixed, grip open, all the
    # way to the floor (start_z - 0.25 = 0.10). No wrench contact stop in M5.
    prev_z = HOME[2]
    for i in range(25):
        action = call()
        np.testing.assert_allclose(action[0], HOME[0], atol=1e-6)
        np.testing.assert_allclose(action[1], HOME[1], atol=1e-6)
        np.testing.assert_allclose(action[2], prev_z - 0.01, atol=1e-6)
        np.testing.assert_allclose(action[3:7], HOME[3:7], atol=1e-6)
        np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
        prev_z = float(action[2])
    assert abs(prev_z - 0.10) < 1e-6, prev_z
    print("descend OK: 25 calls, z 0.35 -> 0.10, 0.01 m/call, grip open")

    # At the floor this call transitions to CLOSE (grip still open), the
    # next call closes the gripper to 0.90.
    action = call()
    np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
    action = call()
    np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    print("floor stop OK: descend ends at start_z - 0.25, grip closes to 0.90")

    # 4. CLOSE: 9 more calls holding position, grip 0.90.
    for i in range(9):
        action = call()
        np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    print("close OK: 10 calls holding position, grip 0.90")

    # M7 VERIFY: one call reading the measured grip (0.60, blocked by the
    # object under the start pose), so the policy proceeds to LIFT at once
    # instead of retrying. The action still holds the floor pose, grip 0.90.
    action = call()
    np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    print("verify OK: blocked grip 0.60 read, LIFT follows, no retry")

    # 5. LIFT: 0.01 m/call up to start_z + 0.05 = 0.40, grip held 0.90.
    for i in range(30):
        action = call()
        np.testing.assert_allclose(action[2], prev_z + 0.01, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
        prev_z = float(action[2])
    assert abs(prev_z - 0.40) < 1e-6, prev_z
    action = call()
    np.testing.assert_allclose(action[2], 0.40, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    print("lift+hold OK: z 0.10 -> 0.40, 0.01 m/call, grip held 0.90")

    # 6. Second session: descend to the floor, fault holds.
    second = Peer(connect())
    assert second.session_id != first.session_id
    home2 = np.array([0.30, 0.10, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    measured2 = home2.copy()
    grip2 = 0.0

    def call2(status=0):
        nonlocal measured2, grip2
        answer = second.infer(_synthetic_observation(measured2, grip=grip2, status=status))
        action = _action(answer)
        measured2 = action[:7].copy()
        grip2 = float(action[7])
        return action

    for i in range(20):  # approach
        action = call2()
        np.testing.assert_allclose(action[:7], home2, atol=1e-6)
    # Fault during descend: target must not move while status == 3.
    for i in range(5):
        action = call2()
    z_before_fault = float(action[2])
    for i in range(3):
        action = call2(status=3)
        np.testing.assert_allclose(action[2], z_before_fault, atol=1e-6)
    # Resume and descend to the floor (home_z - 0.25 = 0.05).
    floor = home2[2] - 0.25
    for i in range(60):
        action = call2()
        assert action[2] >= floor - 1e-6, action[2]
        if abs(action[7] - 0.90) < 1e-6:
            break
    assert abs(float(action[2]) - floor) < 1e-6, action[2]
    print("floor+fault OK: descend stops at start_z - 0.25, faulted arm holds")

    # 7. Parallel sessions are independent (first session still holds 0.40).
    action = call()
    np.testing.assert_allclose(action[2], 0.40, atol=1e-6)
    print("parallel sessions OK")

    # 8. Missing ee_pose fails loudly instead of commanding a wild target.
    third = Peer(connect())
    obs = _synthetic_observation(HOME)
    del obs["robot_state.ee_pose"]
    answer = third.infer(obs)
    assert protocol.ERROR in answer, answer
    print("missing-pose OK: server errors instead of commanding blind")

    # 13. (M5) A full pick on a MINIMAL observation: only the three fields
    # the observation codec selects. This is what the client actually sends.
    fourth = Peer(connect())
    assert fourth.session_id not in (first.session_id, second.session_id, third.session_id)
    home4 = np.array([0.45, -0.05, 0.40, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    measured4 = home4.copy()
    grip4 = 0.0
    object4 = (float(home4[0]), float(home4[1]))

    def call4(status=0):
        nonlocal measured4, grip4
        answer = fourth.infer(_minimal_observation(measured4, grip=grip4, status=status))
        action = _action(answer)
        measured4 = action[:7].copy()
        grip4 = _sim_grip_for(float(action[7]), measured4, object4)
        return action

    for i in range(20):  # approach
        action = call4()
        np.testing.assert_allclose(action[:7], home4, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
    for i in range(3):  # M8 probe fallback on the blob-free wrist image
        action = call4()
        np.testing.assert_allclose(action[:7], home4, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
    prev_z = home4[2]
    for i in range(25):  # descend to the floor (home_z - 0.25 = 0.15)
        action = call4()
        np.testing.assert_allclose(action[2], prev_z - 0.01, atol=1e-6)
        prev_z = float(action[2])
    assert abs(prev_z - 0.15) < 1e-6, prev_z
    action = call4()  # at the floor -> CLOSE, grip still open
    np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
    action = call4()
    np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    for i in range(9):  # close
        action = call4()
        np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    action = call4()  # M7 VERIFY: blocked grip 0.60, LIFT follows, no retry
    np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    for i in range(30):  # lift to start_z + 0.05 = 0.45
        action = call4()
        np.testing.assert_allclose(action[2], prev_z + 0.01, atol=1e-6)
        prev_z = float(action[2])
    assert abs(prev_z - 0.45) < 1e-6, prev_z
    action = call4()
    np.testing.assert_allclose(action[2], 0.45, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    print("minimal-observation pick OK: full pick on ee_pose + status + grip + wrist image")

    # 16. (M7) The grasp-verified offset search, on minimal observations.
    # A drive helper: perfect tracking + the gripper model; echo=True
    # models a client that echoes the commanded grip instead of measuring.
    def drive_search(home, object_xy, max_calls, echo=False):
        peer = Peer(connect())
        measured_s = np.asarray(home, dtype=np.float32).copy()
        grip_s = 0.0
        trace = []

        def call_s(status=0):
            nonlocal measured_s, grip_s
            answer = peer.infer(_minimal_observation(measured_s, grip=grip_s, status=status))
            action = _action(answer)
            measured_s = action[:7].copy()
            grip_s = _sim_grip_for(float(action[7]), measured_s, object_xy, echo=echo)
            trace.append((float(action[0]), float(action[1]), float(action[2]), float(action[7])))
            return action

        for _ in range(max_calls):
            call_s()
        return peer, trace

    def first_lift(trace, floor_z):
        """Index of the first LIFT call: z rises off the floor while the
        gripper is closed (0.90). APPROACH sits at the start height, so a
        plain 'z > floor' test would fire at index 0; and RETRY also
        rises off the floor, but with the gripper open (0.0), so the grip
        condition is what separates LIFT from RETRY."""
        for i in range(1, len(trace)):
            if (trace[i][2] > floor_z + 1e-6 and trace[i - 1][2] <= floor_z + 1e-6
                    and abs(trace[i][3] - 0.90) < 1e-6):
                return i
        return None

    # (a) Object under the start pose: one attempt. APPROACH 20 + PROBE
    # fallback 3 + DESCEND 25 + floor-transition 1 + CLOSE 10 + VERIFY 1
    # = 60 calls before the first LIFT call raises z.
    home_a = np.array([0.40, 0.00, 0.35, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    peer_a, trace_a = drive_search(home_a, (0.40, 0.00), 100)
    assert len(trace_a) == 100, len(trace_a)
    first_lift_a = first_lift(trace_a, 0.10)
    assert first_lift_a == 60, first_lift_a
    assert abs(trace_a[-1][0] - 0.40) < 1e-6 and abs(trace_a[-1][1] - 0.00) < 1e-6, trace_a[-1]
    assert abs(trace_a[-1][2] - 0.40) < 1e-6 and abs(trace_a[-1][3] - 0.90) < 1e-6, trace_a[-1]
    peer_a.close()
    print("search (a) OK: object at centre, one attempt, LIFT starts at call 61")

    # (b) Object at +0.06 m in x: the centre attempt reads an empty close,
    # RETRY moves to +0.06, the second attempt reads the blocked grip and
    # LIFT holds the object there.
    home_b = np.array([0.40, 0.00, 0.35, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    peer_b, trace_b = drive_search(home_b, (0.46, 0.00), 250)
    assert max(x for x, _, _, _ in trace_b) >= 0.455, trace_b[::25]
    assert abs(trace_b[-1][0] - 0.46) < 1e-6 and abs(trace_b[-1][1] - 0.00) < 1e-6, trace_b[-1]
    assert abs(trace_b[-1][2] - 0.40) < 1e-6 and abs(trace_b[-1][3] - 0.90) < 1e-6, trace_b[-1]
    first_lift_b = first_lift(trace_b, 0.10)
    assert first_lift_b is not None and first_lift_b > 60, first_lift_b  # a retry happened before lifting
    peer_b.close()
    print("search (b) OK: object at +0.06 x, retry finds it, LIFT holds it at x=0.46")

    # (c) No object anywhere, echo grip: the tour visits +0.06 and -0.06
    # in x and ends back at the centre with the M6 end state.
    home_c = np.array([0.40, 0.00, 0.35, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    peer_c, trace_c = drive_search(home_c, None, 600, echo=True)
    assert max(x for x, _, _, _ in trace_c) >= 0.455, trace_c[::50]
    assert min(x for x, _, _, _ in trace_c) <= 0.345, trace_c[::50]
    assert abs(trace_c[-1][0] - 0.40) < 1e-6 and abs(trace_c[-1][1] - 0.00) < 1e-6, trace_c[-1]
    assert abs(trace_c[-1][2] - 0.40) < 1e-6 and abs(trace_c[-1][3] - 0.90) < 1e-6, trace_c[-1]
    peer_c.close()
    print("search (c) OK: no object, echo grip, full tour ends at centre like M6")

    # 17. (M8) Wrist-camera visual servo. Synthetic wrist camera: 128x128,
    # table grey, a red object disc whose pixel position is
    # centre + K(z) @ (object_xy - ee_xy), K scaling with 1/height above
    # the table (table at the descent floor). Dark gripper fingers intrude
    # into the bottom strip, which the detector must exclude.
    K0 = np.array([[-800.0, 150.0], [120.0, 900.0]])  # px per metre at home height

    def _wrist_image(ee_xyz, object_xy, home_z):
        img = np.full((128, 128, 3), 100, dtype=np.uint8)
        img[112:, 44:84] = (30, 30, 30)  # gripper fingers, bottom strip
        if object_xy is not None:
            height = max(float(ee_xyz[2]) - (home_z - 0.25), 0.05)
            k = K0 * (0.25 / height)
            px = np.array([64.0, 64.0]) + k @ (np.asarray(object_xy) - np.asarray(ee_xyz[:2]))
            yy, xx = np.mgrid[0:128, 0:128]
            img[(xx - px[0]) ** 2 + (yy - px[1]) ** 2 <= 100] = (220, 30, 30)
        return img

    def drive_vision(home, object_xy, max_calls, static_blob=False, image_xy=None):
        peer = Peer(connect())
        measured_v = np.asarray(home, dtype=np.float32).copy()
        grip_v = 0.0
        trace = []

        def call_v(status=0):
            nonlocal measured_v, grip_v
            obs = _minimal_observation(measured_v, grip=grip_v, status=status)
            if static_blob:
                img = np.full((128, 128, 3), 100, dtype=np.uint8)
                img[20:34, 20:34] = (220, 30, 30)  # clutter fixed in pixels
                obs["image.wrist"] = img
            else:
                obs["image.wrist"] = _wrist_image(measured_v, image_xy if image_xy is not None else object_xy, float(home[2]))
            answer = peer.infer(obs)
            action = _action(answer)
            measured_v = action[:7].copy()
            grip_v = _sim_grip_for(float(action[7]), measured_v, object_xy)
            trace.append((float(action[0]), float(action[1]), float(action[2]), float(action[7])))
            return action

        for _ in range(max_calls):
            call_v()
        return peer, trace

    # (a) Object at (+0.05, -0.04): no M7 tour offset is within the grip
    # tolerance of it, so only the servo can grasp it, on attempt 0.
    home_v = np.array([0.40, 0.00, 0.35, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    peer_v, trace_v = drive_vision(home_v, (0.45, -0.04), 220)
    assert abs(trace_v[-1][0] - 0.45) < 0.01 and abs(trace_v[-1][1] + 0.04) < 0.01, trace_v[-1]
    assert abs(trace_v[-1][2] - 0.40) < 1e-6 and abs(trace_v[-1][3] - 0.90) < 1e-6, trace_v[-1]
    lift_v = first_lift(trace_v, 0.10)
    assert lift_v is not None and lift_v < 140, lift_v  # servo path, no tour
    peer_v.close()
    print("vision (a) OK: probe Jacobian + servo centres the blob, grasp at (+0.05, -0.04) on attempt 0")

    # (b) A pixel-static clutter blob does not move with the EE, so the
    # probe Jacobian is degenerate: vision must turn off and the M7 tour
    # finds the object at +0.06 x.
    peer_w, trace_w = drive_vision(home_v, (0.46, 0.00), 300, static_blob=True)
    assert abs(trace_w[-1][0] - 0.46) < 1e-6 and abs(trace_w[-1][1] - 0.00) < 1e-6, trace_w[-1]
    assert abs(trace_w[-1][2] - 0.40) < 1e-6 and abs(trace_w[-1][3] - 0.90) < 1e-6, trace_w[-1]
    peer_w.close()
    print("vision (b) OK: static clutter -> degenerate Jacobian -> vision off -> M7 tour grasps at +0.06 x")

    # (c) M8.1 coverage: the wrist image shows a decoy blob at (-0.05, 0)
    # while the graspable object sits at (+0.06, 0). The servo attempt at
    # the decoy fails, and the prepended-tour design must still find the
    # object on the M7 +0.06 attempt -- M8's tour-around-servo-point
    # could not reach it from -0.05.
    peer_x, trace_x = drive_vision(home_v, (0.46, 0.00), 400, image_xy=(0.35, 0.00))
    assert abs(trace_x[-1][0] - 0.46) < 1e-6 and abs(trace_x[-1][1] - 0.00) < 1e-6, trace_x[-1]
    assert abs(trace_x[-1][2] - 0.40) < 1e-6 and abs(trace_x[-1][3] - 0.90) < 1e-6, trace_x[-1]
    peer_x.close()
    print("vision (c) OK: decoy servo point fails, prepended M7 tour still grasps at +0.06 x")

    first.close()
    second.close()
    third.close()
    fourth.close()
    server.shutdown()
    thread.join(10)
    assert not thread.is_alive(), "server thread did not stop"
    assert not errors, errors
    print("M8.1 PICK TEST PASSED")


if __name__ == "__main__":
    main()
