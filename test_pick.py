"""Local wire test for the PhAIL scripted pick policy server (M3).

No simulator, no GPU, no network: starts the server in-process on an
ephemeral port and drives it with the raw WebSocket client wire from
``positronic-wire`` (same pattern as the ``positronic-model-server`` package's
own ``tests/test_model_server.py``).

The test simulates a perfectly tracking arm: each observation reports the
previously commanded target as the measured end-effector pose. That tests
the POLICY LOGIC (phase machine, step caps, gripper timing, safety clamps),
not the robot or the simulator; a real score still needs the practice eval.

Checks:
1. handshake reaches READY on protocol v3 and the handshake meta carries the
   declared client stack (change_ee_frame v2, absolute_position_action v1,
   chunked_schedule v2);
2. APPROACH holds the start pose with the gripper open for 20 calls;
3. DESCEND lowers z by exactly 0.01 m/call, keeps x/y/quaternion, grip open,
   and stops on a wrench-force contact spike (next call the grip closes);
4. CLOSE holds position with grip 0.90 for 10 calls;
5. LIFT raises z by 0.01 m/call to start_z + 0.05 with grip held 0.90, then
   HOLD keeps the lifted pose;
6. without contact, DESCEND stops at the floor (start_z - 0.25 m) and never
   goes below it; a faulted arm (status 3) holds its target;
7. every action is 8-D float32 [x, y, z, qw, qx, qy, qz, grip], finite, grip
   in [0, 1], served within 15 s;
8. two parallel sessions keep independent state (different start poses);
9. an observation with no ee_pose fails loudly (error message, no wild
   Cartesian target) and a clean end_session handshake and server shutdown;
10. (M3) the declared action args are explicit (tgt_ee_pose_key,
    tgt_grip_key, rotation_rep) and the handshake metadata states ee_frames
    (site gripper for both pose keys) -- the two M2 submission faults;
11. (M3) the declared stack builds as the platform client builds it: each
    codec from its spec args (``Codec.from_spec_args``). Skipped when the
    ``positronic`` package is not installed (local venv); the CI workflow
    installs positronic 0.4.13, so it runs there.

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

from server import PickModel  # noqa: E402

HOME = np.array([0.40, 0.00, 0.35, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _synthetic_observation(pose, grip=0.0, wrench=None, status=0):
    return {
        "task": "Pick up the cup",
        "robot_state.q": np.zeros(7, dtype=np.float32),
        "robot_state.dq": np.zeros(7, dtype=np.float32),
        "robot_state.ee_pose": np.asarray(pose, dtype=np.float32),
        "robot_state.ee_wrench": np.asarray(
            wrench if wrench is not None else [0.0] * 6, dtype=np.float32
        ),
        "robot_state.status": np.int64(status),
        "grip": np.float32(grip),
        "image.wrist": np.zeros((2, 2, 3), dtype=np.uint8),
        "image.exterior": np.zeros((2, 2, 3), dtype=np.uint8),
        "image.exterior_2": np.zeros((2, 2, 3), dtype=np.uint8),
    }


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
    action = np.asarray(result["action"], dtype=np.float32)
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
    components = [node["name"] for node in stack["seq"]]
    assert components == ["change_ee_frame", "absolute_position_action", "chunked_schedule"], components
    versions = {node["name"]: node["version"] for node in stack["seq"]}
    assert versions == {"change_ee_frame": 2, "absolute_position_action": 1, "chunked_schedule": 2}, versions
    assert first.max_in_flight == 1
    print("handshake OK: protocol v3, stack", components, versions)

    # 10. (M3) The declared action args are explicit: the platform client
    # requires tgt_ee_pose_key/tgt_grip_key and M2 declared none.
    by_name = {node["name"]: node for node in stack["seq"]}
    action_args = by_name["absolute_position_action"]["args"]
    assert action_args["tgt_ee_pose_key"] == "robot_command.pose", action_args
    assert action_args["tgt_grip_key"] == "target_grip", action_args
    assert action_args["rotation_rep"] == "quat", action_args
    # The handshake metadata must state ee_frames: the platform reads the
    # frame from metadata, and M2 stated none, so the rig sent no ee_pose.
    ee_frames = first.meta.get("ee_frames")
    assert ee_frames == {
        "robot_state.ee_pose": {"site": "gripper"},
        "robot_command.pose": {"site": "gripper"},
    }, ee_frames
    print("declaration OK: action args explicit, ee_frames in metadata")

    # 11. (M3) The declared stack builds as the platform client builds it:
    # each codec from its spec args. Skipped when the positronic package
    # is not installed (local venv); CI installs positronic 0.4.13.
    try:
        from positronic.policy.codecs import AbsolutePositionAction, ChangeEEFrame
    except ImportError:
        print("client-stack construction check SKIPPED: positronic package not installed")
    else:
        apa = AbsolutePositionAction.from_spec_args(**by_name["absolute_position_action"]["args"])
        assert apa.tgt_ee_pose_key == "robot_command.pose", apa.tgt_ee_pose_key
        assert apa.tgt_grip_key == "target_grip", apa.tgt_grip_key
        cef = ChangeEEFrame.from_spec_args(**by_name["change_ee_frame"]["args"])
        assert "robot_state.ee_pose" in cef.meta["ee_frames"], cef.meta
        assert cef.meta["ee_frames"]["robot_state.ee_pose"]["site"] == "gripper", cef.meta
        print("client-stack construction OK: AbsolutePositionAction + ChangeEEFrame build from the declaration")

    # Drive the episode with perfect tracking: measured pose = last target.
    measured = HOME.copy()
    grip = 0.0

    def call(wrench=None, status=0):
        nonlocal measured, grip
        answer = first.infer(_synthetic_observation(measured, grip=grip, wrench=wrench, status=status))
        action = _action(answer)
        measured = action[:7].copy()
        grip = float(action[7])
        return action

    # 2. APPROACH: 20 calls holding the start pose, gripper open.
    for i in range(20):
        action = call()
        np.testing.assert_allclose(action[:7], HOME, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
    print("approach OK: 20 calls holding start pose, grip open")

    # 3. DESCEND: 0.01 m/call down, x/y/quaternion fixed, grip open.
    prev_z = HOME[2]
    for i in range(10):
        action = call()
        np.testing.assert_allclose(action[0], HOME[0], atol=1e-6)
        np.testing.assert_allclose(action[1], HOME[1], atol=1e-6)
        np.testing.assert_allclose(action[2], prev_z - 0.01, atol=1e-6)
        np.testing.assert_allclose(action[3:7], HOME[3:7], atol=1e-6)
        np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
        prev_z = float(action[2])
    assert abs(prev_z - 0.25) < 1e-6, prev_z
    print("descend OK: 10 calls, z 0.35 -> 0.25, 0.01 m/call, grip open")

    # Contact spike: this call transitions to CLOSE (grip still open), the
    # next call closes the gripper to 0.90.
    action = call(wrench=[0.0, 0.0, -15.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.0, atol=1e-6)
    action = call()
    np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    print("contact stop OK: wrench spike halts descend, grip closes to 0.90")

    # 4. CLOSE: 9 more calls holding position, grip 0.90.
    for i in range(9):
        action = call()
        np.testing.assert_allclose(action[2], prev_z, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    print("close OK: 10 calls holding position, grip 0.90")

    # 5. LIFT: 0.01 m/call up to start_z + 0.05 = 0.40, grip held 0.90.
    for i in range(15):
        action = call()
        np.testing.assert_allclose(action[2], prev_z + 0.01, atol=1e-6)
        np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
        prev_z = float(action[2])
    assert abs(prev_z - 0.40) < 1e-6, prev_z
    action = call()
    np.testing.assert_allclose(action[2], 0.40, atol=1e-6)
    np.testing.assert_allclose(action[7], 0.90, atol=1e-6)
    print("lift+hold OK: z 0.25 -> 0.40, 0.01 m/call, grip held 0.90")

    # 6. Second session: descend to the floor without contact, fault holds.
    second = Peer(connect())
    assert second.session_id != first.session_id
    home2 = np.array([0.30, 0.10, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    measured2 = home2.copy()
    grip2 = 0.0

    def call2(wrench=None, status=0):
        nonlocal measured2, grip2
        answer = second.infer(_synthetic_observation(measured2, grip=grip2, wrench=wrench, status=status))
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

    first.close()
    second.close()
    third.close()
    server.shutdown()
    thread.join(10)
    assert not thread.is_alive(), "server thread did not stop"
    assert not errors, errors
    print("M3 PICK TEST PASSED")


if __name__ == "__main__":
    main()
