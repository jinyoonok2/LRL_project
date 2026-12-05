"""Release a failed grasp, then replan to pre-grasp and retry opening."""


class RecoveryController:
    """Adapter over the existing door expert, with no learned-policy fallback."""

    def __init__(self, task, delegate, metadata, release_steps=5):
        if release_steps < 1:
            raise ValueError("At least one release step is required")
        self.task = task
        self.delegate = delegate
        self.metadata = metadata
        self.release_steps = release_steps
        self.release_count = 0
        self.holding_grasp = False

    def reset(self):
        self.release_count = 0
        self.holding_grasp = False
        self.delegate.reset()

    def get_action(self, observation):
        if self.release_count < self.release_steps:
            action = self.task.env.current_robot.robot_view.get_noop_ctrl_dict()
            action.update(self.delegate.config.policy_config.left_gripper_open_command)
            action.update(self.delegate.config.policy_config.right_gripper_open_command)
            self.release_count += 1
            return action
        # Do not release a successful grasp before the dataset duration check.
        # The rollout runner stops as soon as its required count is reached.
        if self.task.judge_success() and self.task.handle_grasped():
            self.holding_grasp = True
            action = self.task.env.current_robot.robot_view.get_noop_ctrl_dict()
            action.update(self.delegate._get_gripper_close_command())
            return action
        self.holding_grasp = False
        # The expert begins at REACH_PRE_GRASP, retreats/repositions using cuRobo,
        # then reaches the handle, closes, and opens; navigation is not replayed.
        return self.delegate.get_action(observation)

    def get_phase(self):
        if self.holding_grasp:
            return "verify_successful_grasp"
        return "release_failed_grasp" if self.release_count < self.release_steps else self.delegate.get_phase()

    def get_all_phases(self):
        phases = {"release_failed_grasp": 0, **{k: int(v) + 1 for k, v in self.delegate.get_all_phases().items()}}
        phases["verify_successful_grasp"] = max(phases.values()) + 1
        return phases

    def get_info(self):
        return {"phase": self.get_phase(), "recovery": self.metadata}

    @property
    def is_done(self):
        return not self.holding_grasp and self.release_count >= self.release_steps and self.delegate.is_done

    @property
    def planners(self):
        return self.delegate.planners
