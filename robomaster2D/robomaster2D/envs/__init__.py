from copy import deepcopy

from robomaster2D.envs.options import Parameters
from robomaster2D.envs.RMUA_Env_for_RL import RMUA_Multi_agent_Env


class FullMatchEnv(RMUA_Multi_agent_Env):
    """Robomaster-v1: only the match rules can end an episode."""

    def __init__(self, args=None):
        params = Parameters() if args is None else deepcopy(args)
        params.episode_step = 0
        super().__init__(params)
        # frame_num_one_second is a float. PPO uses max_step as a buffer size.
        self.max_step = int(self.max_step)
