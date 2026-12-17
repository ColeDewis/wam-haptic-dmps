#!/usr/bin/env python3

import multiprocessing
import rospy

from policy_interface import Runner
from wam_haptic_dmps.dmp_policy import DMPPolicy


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    rospy.init_node("dmp_runner")

    dof = 7
    hz = 10
    horizon = 1000
    use_camera = False
    use_gripper = False
    camera_configs = {
        "wrist_image": {"serial": "18475182", "exposure_time": 12000, "gain": 8, "fps": 45},
        # "front_image": {"serial": "18475176", "exposure_time": 7000, "gain": 8, "fps": 45},
    }

    def select_demo(path):
        return DMPPolicy(path, dt=1.0 / hz, dof=dof,
                         use_gripper=use_gripper, horizon=horizon)

    runner = Runner(
        remote_ip="127.0.0.1",
        recv_port=6554,
        dof=dof,
        camera_configs=camera_configs if use_camera else {},
        base_policy=None,
        base_ports=(10000, 20000),
        res_policy=None,
        res_ports=(10001, 20001),
        loop_hz=hz,
        debug=use_camera,
        save_dir="/home/user/wam_ros/wam_ws/src/wam_haptic_dmps/dataset",
        on_select_demo=select_demo,
        episode_name=lambda i: f"episode_{i}",
        image_size=(128, 128),
    )
    rospy.on_shutdown(lambda: setattr(runner, "system_running", False))
    runner.run()
