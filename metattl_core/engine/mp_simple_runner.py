from metattl_core.engine.simple_runner import SimpleRunner
import multiprocessing
import concurrent.futures
import multiprocessing
import copy
import traceback
from typing import Dict, Any, List

from metattl_core.environments.jericho.openai_helpers import chat_completion_with_retries, init_global_client

def _worker_run_full_episode(
    task_id: int, 
    task_config: Dict, 
    env_cls: Any, 
    agent_cls: Any, 
    env_args: Dict, 
    agent_args: Dict, 
    meta_llm_cfg: Dict, 
    api_cfg: Dict,
    log: bool,
):
    """
    """
    try:
        if api_cfg:
            init_global_client(base_url=api_cfg.get('base_url'), api_key=api_cfg.get('api_key'))

        meta_client = None
        if meta_llm_cfg.get("base_url"):
            from openai import OpenAI
            meta_client = OpenAI(
                base_url=meta_llm_cfg["base_url"],
                api_key=meta_llm_cfg.get("api_key", "EMPTY"),
                timeout=120.0,
            )

        full_env_args = {**task_config, **env_args}
        env = env_cls.from_dict(full_env_args)
        # A task may carry its own agent kwargs (e.g. a per-task system_prompt), so a
        # single batch can evaluate several meta-prompts in one parallel sweep.
        agent = agent_cls(**{**agent_args, **task_config.get("_agent_args_override", {})})
        
        # 2. Reset
        obs, info = env.reset()
        agent.reset()
        agent.update_from_env(observation=obs, reward=0, done=False, info=info)
        
        max_meta_steps = env.meta_cfg.get("max_episodes", 3)

        # Some outer-loop optimisers only need the current expert's trajectory
        # as reflection material.  For those proposal rollouts, an episode-0
        # success contains no meta-agent action to learn from, so avoid the
        # remaining actor/meta calls.  This is deliberately opt-in: validation
        # and ordinary evaluation keep their full fixed horizon.
        ep0_score = float(info.get("raw_info", {}).get("score", 0.0))
        early_stop_on_initial_success = bool(
            env.meta_cfg.get("early_stop_on_initial_success", False)
        )
        ep0_early_stop = early_stop_on_initial_success and ep0_score >= 1.0
        agent.trajectory.ep0_score = ep0_score
        # Preserve the actual baseline verdict even when max_meta_steps=0.
        # This lets a one-episode pre-screen distinguish a genuine score of 0
        # from a missing evaluator result or infrastructure/model failure.
        agent.trajectory.ep0_info = copy.deepcopy(info)
        agent.trajectory.planned_score_horizon = max_meta_steps + 1
        agent.trajectory.early_stopped_on_initial_success = ep0_early_stop

        if ep0_early_stop and log:
            print(
                f"   ✅ Task {task_id} succeeded in episode 0; skipping all "
                "meta-guided episodes."
            )

        for step in range(0 if ep0_early_stop else max_meta_steps):
            # Freeze this round's conversation snapshot before any model call.
            messages = agent.chat_completions

            if log:
                print(f"--- 🔄 Task {task_id} | Step {step+1}/{max_meta_steps} ---")

            extract_guidance = getattr(agent, "extract_guidance", None)
            response = chat_completion_with_retries(
                model=meta_llm_cfg["model"],
                messages=messages,
                extra_body=meta_llm_cfg.get("extra_body"),
                reasoning_effort=meta_llm_cfg.get("reasoning_effort"),
                content_parser=extract_guidance,
                call_context=f"Meta-Agent task={task_id} step={step + 1}",
                client=meta_client,  # None unless meta_llm_cfg has its own base_url
            )
            response_text = response.choices[0].message.content
            action = agent.update_from_model(response_text)
            
            if log:
                print(f"   💡 [Task {task_id}] Feedback: {action.action[:100]}...")
            
            next_obs, reward, done, info = env.step(action.action)
            
            agent.update_from_env(observation=next_obs, reward=reward, done=done, info=info)
            
            if agent.trajectory.steps:
                last_step = agent.trajectory.steps[-1]
                last_step.reward = reward
                last_step.info.update(info)
                
            if done:
                if log:
                    print(f"   ✅ Task {task_id} finished (Max episodes reached).")
                break

        if log:
            print(f"🏁 [Task {task_id}] Complete. Final Reward: {agent.trajectory.reward}")
            
        agent.trajectory.task = task_config
        agent.trajectory.full_history = agent.messages
        return agent.trajectory
        
    except Exception as e:
        print(f"❌ Worker {task_id} failed: {e}")
        traceback.print_exc()
        return None

class SimpleRunnerMP(SimpleRunner):
    def execute_tasks(self, tasks, api_cfg, max_concurrent=32):
        
        
        ctx = multiprocessing.get_context("spawn")
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_concurrent, mp_context=ctx) as executor:
            futures = [
                executor.submit(
                    _worker_run_full_episode,
                    i, task, 
                    self.env_class, self.agent_class, 
                    self.env_args, self.agent_args, 
                    self.meta_llm_config,
                    api_cfg,
                    self.log,
                )
                for i, task in enumerate(tasks)
            ]
            
            results = []
            for f in concurrent.futures.as_completed(futures):
                if f.result(): results.append(f.result())
                
        return results
