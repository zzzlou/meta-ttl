import copy
from typing import Any, Dict, List, Tuple, Optional
from metattl_core.agents.agent import Action, BaseAgent, Step, Trajectory
from metattl_core.agents.ttl_parsing import extract_last_learn_block
import sys


class TTLCumulativeAgent(BaseAgent):
    def __init__(self, system_prompt, **kwargs):
        self.system_prompt = system_prompt
        self.current_obs_info = {}
        self.step_counter = 0
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._trajectory = Trajectory()
        self.current_obs_info = {}

    def update_from_model(self, response: str, **kwargs) -> Action:
        # Only the final <learn> is actor-facing.  Earlier literal mentions may
        # occur in <think>.  A missing </learn> is tolerated by taking the tail.
        rule = self.extract_guidance(response)
        
        new_step = Step(
            chat_completions=copy.deepcopy(self.messages),
            model_response=response,
            action=Action(action=rule),
            info=copy.deepcopy(self.current_obs_info)
        )
        self._trajectory.steps.append(new_step)
        self.messages.append({"role": "assistant", "content": response})
        return Action(action=rule)

    @staticmethod
    def extract_guidance(response: str) -> str:
        """Preview the action without mutating messages or trajectory state."""
        return extract_last_learn_block(response)

    def update_from_env(self, observation: Any, reward: float, done: bool, info: dict, **kwargs):
        self.current_obs_info = info
        if self.step_counter == 0:
            user_prompt = f"Here is the trajectory of the first task attempt:\n{observation}\n\nPlease reflect on it and give a feedback on how to improve."
        else:
            user_prompt = f"Here is the result of the next task attempt (Round {self.step_counter}):\n{observation}\n\nPlease continue to reflect and provide updated feedback."
     
        self.messages.append({"role": "user", "content": user_prompt})
        self.step_counter += 1

    @property
    def chat_completions(self) -> List[Dict[str, str]]:
        return copy.deepcopy(self.messages)

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory
