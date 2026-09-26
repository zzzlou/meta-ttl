import asyncio
import time
from typing import Dict, Any, Type, List

from metattl_core.agents.agent import BaseAgent
from metattl_core.environments.base.base_env import BaseEnv
from metattl_core.environments.jericho.openai_helpers import chat_completion_with_retries

class SimpleRunner:
    """
    """
    def __init__(
        self,
        agent_class: Type[BaseAgent],
        env_class: Type[BaseEnv],
        agent_args: Dict[str, Any],
        env_args: Dict[str, Any],
        meta_llm_config: Dict[str, Any],
        log=True,
    ):
        self.agent_class = agent_class
        self.env_class = env_class
        self.agent_args = agent_args
        self.env_args = env_args
        self.meta_llm_config = meta_llm_config
        self.log = log

    async def execute_tasks(self, tasks: List[Dict],max_concurrent=15) -> List[Any]:
        if self.log:
            print(f"🐌 [Serial Runner] Starting execution of {len(tasks)} tasks sequentially...")

        results = []
        start_time_all = time.time()
        import traceback
        for i, task in enumerate(tasks):
            try:
                traj = self.run_single_task(i, task)
                if traj:
                    results.append(traj)
            except Exception as e:
                print(f"❌ Task {i} Failed: {e}")
                traceback.print_exc()
        
        total_time = time.time() - start_time_all
        if self.log:
            print(f"🏁 All tasks finished in {total_time:.2f}s")
            
        return results

    async def run_single_task(self, task_id: int, task_config: Dict,):
        if self.log:
            print(f"\n🎬 [SimpleRunner] Start running Task {task_id}...")
        
        full_env_args = {**task_config, **self.env_args}
        env = self.env_class.from_dict(full_env_args)
        
        agent = self.agent_class(**self.agent_args)
        
        obs, info = env.reset()
        agent.reset()
        
        agent.update_from_env(observation=obs, reward=0, done=False, info=info)
        
        max_meta_steps = env.meta_cfg.get("max_episodes", 3)
        
        for step in range(max_meta_steps):
            
            # Freeze this round's conversation snapshot before any model call.
            messages = agent.chat_completions

            if self.log:
                print(f"--- 🔄 Task {task_id} | Optimization Step {step+1}/{max_meta_steps} ---")
                print(f"   🤖 Meta-Agent is giving test time guidance")
            extract_guidance = getattr(agent, "extract_guidance", None)
            response = chat_completion_with_retries(
                model=self.meta_llm_config["model"],
                messages=messages,
                extra_body=self.meta_llm_config.get("extra_body"),
                reasoning_effort=self.meta_llm_config.get("reasoning_effort"),
                content_parser=extract_guidance,
                call_context=f"Meta-Agent task={task_id} step={step + 1}",
            )
            response_text = response.choices[0].message.content
            action = agent.update_from_model(response_text)
            
            if self.log:
                print(f"   💡 Feedback Generated: {action.action}...")
            
            next_obs, reward, done, info = env.step(action.action)
            
            agent.update_from_env(observation=next_obs, reward=reward, done=done, info=info)
            
            if agent.trajectory.steps:
                last_step = agent.trajectory.steps[-1]
                last_step.reward = reward
                last_step.info.update(info)
                
            if done:
                if self.log:
                    print(f"   ✅ Task {task_id} finished (Max episodes reached).")
                break
        if self.log:
            print(f"🏁 [SimpleRunner] Task {task_id} Complete. Final Reward: {agent.trajectory.reward}")
        agent.trajectory.task = task_config
        agent.trajectory.full_history = agent.messages
        return agent.trajectory
