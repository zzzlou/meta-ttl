import traceback
import json
import math
import os
import re
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from browsergym.experiments import Agent, AbstractAgentArgs
from browsergym.utils.obs import flatten_axtree_to_str, flatten_dom_to_str, prune_html
from warnings import warn

from metattl_core.environments.jericho.openai_helpers import chat_completion_with_retries, extract_json_from_response, TokenLimitExceededError

from .utils.utils import (
    generate_trajectory_summary,
    generate_history_summary,
    dump_obs,
    build_action_record,
    generate_actor_step_summary,
)
from .utils.chat_api import ChatModelArgs
from .utils.llm_utils import ParseError, retry
from .dynamic_prompting import ActionSpace


from . import dynamic_prompting

class StateNode:
    def __init__(self, state, instruction, reward=0.0):
        self.state = state
        self.instruction = instruction
        self.reward = reward
        self.response = ""

@dataclass
class MemoryAgentArgs(AbstractAgentArgs):    
    flags: dynamic_prompting.Flags = field(default_factory=lambda: dynamic_prompting.Flags())
    args: any = None 

    def make_agent(self):
        return BrowserGymMemoryAgent(
            args=self.args, 
            flags=self.flags
        )

class BrowserGymMemoryAgent(Agent):
    def __init__(
        self,
        args,
        flags: dynamic_prompting.Flags = None,
        guiding_prompt: str = None,
    ):
        self.args = args
        self.flags = flags
        self.guiding_prompt = guiding_prompt or "Explore systematically and examine objects to make progress."

        self.game_history = []
        self.step_summaries = []

        # Data enriched post-episode by run_single_episode (from browsergym StepInfo files)
        self.final_obs = ""
        self.final_url = ""
        self.final_action_error = ""
        self.final_terminated = False
        self.final_truncated = False

        self.action_space = ActionSpace(self.flags)

        # How many trailing steps keep their full AX tree in the prompt.
        # 0 => only the current step is shown raw; every earlier step is a
        # cached goal-conditioned summary plus its semantic action.
        self.recent_window_size = int(getattr(self.args, "recent_window_size", 0) or 0)
        # LLM-level generation attempts for a schema-valid action (transport
        # retries are handled separately by chat_completion_with_retries).
        self.max_action_attempts = max(1, int(getattr(self.args, "max_action_attempts", 3) or 3))

    def start_episode(self):
        """Reset intra-episode memory."""
        self.game_history = []
        self.step_summaries = []
        self.final_obs = ""
        self.final_url = ""
        self.final_action_error = ""
        self.final_terminated = False
        self.final_truncated = False
        print(f"Using guiding prompt: '{self.guiding_prompt}'")

    def end_episode(self, state, score, success, llm_analysis, task_goal=None, user_instruction=None, screenshots_dir=None):
        """
        """
        print(f"Ending episode with score: {score}. Success: {success}")

    def obs_preprocessor(self, obs: dict) -> dict:
        """
        """
        obs = obs.copy()
        obs["dom_txt"] = flatten_dom_to_str(
            obs["dom_object"],
            with_visible=self.flags.extract_visible_tag,
            with_center_coords=self.flags.extract_coords == "center",
            with_bounding_box_coords=self.flags.extract_coords == "box",
            filter_visible_only=self.flags.extract_visible_elements_only,
        )
        obs["axtree_txt"] = flatten_axtree_to_str(
            obs["axtree_object"],
            with_visible=self.flags.extract_visible_tag,
            with_center_coords=self.flags.extract_coords == "center",
            with_bounding_box_coords=self.flags.extract_coords == "box",
            filter_visible_only=self.flags.extract_visible_elements_only,
        )
        obs["pruned_html"] = prune_html(obs["dom_txt"])
        return obs

    def _history_entry_text(self, idx, entry, full_state):
        """Render one past step. `full_state` decides raw AX tree vs cached summary."""
        parts = []
        if full_state:
            parts.append(f"Step {idx}:")
            parts.append(f"State:\n{entry.get('state', '')}")
            if entry.get('url'):
                parts.append(f"URL: {entry.get('url')}")
            parts.append(f"Action: {entry.get('action_semantic') or entry.get('action', 'N/A')}")
            if entry.get('action_error'):
                parts.append(f"Action error: {' '.join(str(entry['action_error']).split())}")
        else:
            # Cached summary already carries "Step N:", URL, semantic action and
            # any action error, appended deterministically at write time.
            summary = entry.get('summary')
            if summary:
                parts.append(summary)
            else:
                parts.append(f"Step {idx}: {entry.get('action_semantic') or entry.get('action', 'N/A')}")
                if entry.get('action_error'):
                    parts.append(f"Action error: {' '.join(str(entry['action_error']).split())}")

        reasoning = self._extract_action_reasoning(entry.get('full_response'), entry.get('action'))
        if reasoning:
            parts.append(f"Action Reasoning: {reasoning}")
        return "\n".join(parts)

    def get_prompts(self, state_node, last_action_error=None):
        """
        Build the actor prompt.

        Layout:
            Task goal + guidance  (system)
            Earlier step summaries + semantic actions + action errors
            Current raw AX tree (+ error from the previous action)
            Action space + response contract  (system)
        """
        # ------------------------------------------------------------------
        # 1. Intra-episode history
        # ------------------------------------------------------------------
        memory_parts = []
        history_length = len(self.game_history)
        window = max(0, min(self.recent_window_size, history_length))
        old_steps_count = history_length - window

        if old_steps_count > 0:
            memory_parts.append(f"=== Earlier steps summary (0-{old_steps_count-1}) ===")
            for idx in range(old_steps_count):
                memory_parts.append(self._history_entry_text(idx, self.game_history[idx], full_state=False))
                memory_parts.append("")

        # Only emit the section when it actually holds steps; with window == 0
        # the old code produced an empty "=== Recent steps (3-2) ===" header.
        if window > 0:
            memory_parts.append(f"=== Recent steps ({old_steps_count}-{history_length-1}) ===")
            for idx in range(old_steps_count, history_length):
                memory_parts.append(self._history_entry_text(idx, self.game_history[idx], full_state=True))
                memory_parts.append("")

        memory_text = "\n".join(memory_parts)

        # ------------------------------------------------------------------
        # 2. Current step (always the raw AX tree)
        # ------------------------------------------------------------------
        if memory_text:
            memory_text += "\n\n"
        memory_text += f"=== Current step ({history_length}) ===\n"
        if last_action_error:
            memory_text += (
                "Your previous action FAILED with this error:\n"
                f"{' '.join(str(last_action_error).split())}\n"
                "Do not repeat that action unchanged.\n\n"
            )
        memory_text += f"Step {history_length}: State:\n{state_node.state}\n"

        # ------------------------------------------------------------------
        # 3. System prompt
        # ------------------------------------------------------------------
        sys_prompt = f"""You are an intelligent web agent that interacts with real web pages on behalf of the user. Your goal is to accurately follow the user's natural language instructions by selecting and executing appropriate web actions.

User's instructions: {state_node.instruction}"""

        if self.guiding_prompt:
            sys_prompt += f"\n\nFollow this guide: {self.guiding_prompt}"

        sys_prompt += f"""

## Available Actions
The available actions you can take are:
{self.action_space.prompt}

## Rules
- send_msg_to_user(...) ENDS the task immediately. Everything you send must be the complete final answer covering every part of the instruction. Never use it to report progress, describe what you are doing, or ask a question.
- If your previous action returned an error, do not repeat it unchanged; pick a different element or a different approach.
- If an action left the URL and the page unchanged, that approach is not working; try another one rather than repeating it.
- Repeating an action is fine when the page did change and the task genuinely needs it (scrolling, selecting items one by one).

## Response Format
You need to think step-by-step, then provide {self.args.top_actions} potential actions.
You must respond with a JSON object containing:
- option1 ... option{self.args.top_actions}: A single action command each (string).
- option1_reasoning ... option{self.args.top_actions}_reasoning: Why you chose that option.
- best_action: The number (1-{self.args.top_actions}) of the best option.
- reasoning: Overall thought process.

Example JSON:
{{
    "reasoning": "I need to click the submit button...",
    "option1": "click('123')",
    "option1_reasoning": "Submits the form",
    "option2": "fill('456', 'text')",
    "option2_reasoning": "Fills text",
    "best_action": 1
}}
"""
        # User Prompt
        user_prompt = f"""Your web browsing history and current state:
{memory_text}

Analyze the current state, consider your recent history, and provide different and useful actions, then choose the best one."""

        return sys_prompt, user_prompt, memory_text

    def _validate_action_response(self, json_response):
        """Local check that the parsed JSON is usable. Returns (ok, error_msg)."""
        n = self.args.top_actions
        if not isinstance(json_response, dict) or not json_response:
            return False, "response is not a JSON object"
        if not str(json_response.get("reasoning", "")).strip():
            return False, "missing or empty field: reasoning"
        for i in range(1, n + 1):
            if not str(json_response.get(f"option{i}", "") or "").strip():
                return False, f"missing or empty field: option{i}"
            if not str(json_response.get(f"option{i}_reasoning", "") or "").strip():
                return False, f"missing or empty field: option{i}_reasoning"
        best = json_response.get("best_action")
        if isinstance(best, str) and best.strip().isdigit():
            best = int(best.strip())
        if isinstance(best, float) and best.is_integer():
            best = int(best)
        if not isinstance(best, int) or isinstance(best, bool):
            return False, f"best_action must be an integer, got {type(json_response.get('best_action')).__name__}"
        if not (1 <= best <= n):
            return False, f"best_action must be between 1 and {n}, got {best}"
        json_response["best_action"] = best
        return True, ""

    def generate_action(self, state_node, url=None, screenshot=None, last_action_error=None):
        """
        Call the LLM for the next action.

        Transport-level failures are already retried inside
        chat_completion_with_retries; the loop here only re-generates when the
        model returns JSON we cannot use (missing options, out-of-range
        best_action, ...). TokenLimitExceededError is never retried.
        """
        sys_prompt, user_prompt, memory_text = self.get_prompts(
            state_node, last_action_error=last_action_error
        )

        image_content = None
        if screenshot is not None:
            import base64
            from io import BytesIO
            from PIL import Image
            import numpy as np

            if isinstance(screenshot, np.ndarray):
                screenshot = Image.fromarray(screenshot)

            buffered = BytesIO()
            screenshot.save(buffered, format="PNG")
            image_content = base64.b64encode(buffered.getvalue()).decode('utf-8')

        # 2. Ask for valid JSON and check the fields ourselves.
        #
        # Deliberately NOT json_schema. A strict schema is a stronger guarantee,
        # but it is not universally supported, and this call path cannot detect
        # rejection: chat_completion_with_retries swallows BadRequestError,
        # sleeps, retries 5x and returns {} rather than raising -- so a provider
        # that refuses the schema costs 5 requests and 25s per attempt and still
        # yields nothing. Measured against the alternative it buys little: across
        # 1150 archived steps, zero were lost to malformed JSON. json_object plus
        # the local validation below covers the same failures at no risk.
        response_format = {"type": "json_object"}

        json_response = None
        full_response = ""
        last_error = ""

        for attempt in range(1, self.max_action_attempts + 1):
            try:
                res_obj = chat_completion_with_retries(
                    model=self.args.llm_model,
                    sys_prompt=sys_prompt,
                    prompt=user_prompt,
                    max_tokens=2000,
                    temperature=self.args.llm_temperature,
                    response_format=response_format,
                    image_content=image_content
                )
            except TokenLimitExceededError:
                print("FATAL: Token limit exceeded.")
                raise

            if not res_obj or not getattr(res_obj, "choices", None):
                # chat_completion_with_retries already exhausted its own
                # transport retries before returning empty. Looping here would
                # just repeat that whole sequence, so stop.
                last_error = "no response from the model (transport retries exhausted)"
                print(f"[action] {last_error}; not retrying.")
                break

            full_response = res_obj.choices[0].message.content or ""

            candidate = extract_json_from_response(full_response)
            ok, err = self._validate_action_response(candidate)
            if ok:
                json_response = candidate
                break

            last_error = err
            print(f"[action] attempt {attempt}/{self.max_action_attempts} invalid: {err}")
            if attempt < self.max_action_attempts:
                user_prompt = (
                    user_prompt.split("\n\nYour previous response was rejected")[0]
                    + f"\n\nYour previous response was rejected: {err}. "
                      "Reply with ONLY a JSON object containing every required field."
                )

        # 3. Pick the action; a legal no-op beats an illegal action.
        action_generation_error = ""
        if json_response is None:
            action_generation_error = last_error or "no valid JSON response"
            print(f"[action] all {self.max_action_attempts} attempts failed ({action_generation_error}); using noop().")
            action_text = "noop()"
        else:
            action_text = str(json_response.get(f"option{json_response['best_action']}", "")).strip()
            if not action_text:
                action_generation_error = f"option{json_response['best_action']} resolved to empty"
                action_text = "noop()"

        action_text = action_text.strip()

        # 4. Structured record of the action, for history / reflection.
        #    normalize_send_msg=False so a send_msg_to_user final answer is
        #    preserved in full instead of being replaced with 'xxx'.
        action_record = build_action_record(action_text, state_node.state)

        # 5. Cached goal-conditioned summary of this step, used as the actor's
        #    history once the raw AX tree scrolls out of the window.
        summary = generate_actor_step_summary(
            step_index=len(self.game_history),
            state=state_node.state,
            task_goal=state_node.instruction,
            action_semantic=action_record["action_semantic"],
            action_error=None,  # filled in on the next step, once known
            url=url,
            llm_model=self.args.llm_model,
            temperature=0.1,
        )
        self.step_summaries.append(summary)

        self._add_to_game_history(
            state_node.state,
            action_record,
            full_response,
            url=url,
            task_goal=state_node.instruction,
            summary=summary,
            last_action_error=last_action_error,
            action_generation_error=action_generation_error,
        )

        return action_text, full_response

    def _record_previous_action_error(self, last_action_error):
        """Attach the error just reported by the env to the step that caused it.

        obs['last_action_error'] describes the PREVIOUS action, so it lands on
        game_history[-1]. The cached summary is amended too, otherwise the error
        would vanish from the actor's history as soon as the raw AX tree for
        that step scrolls out of the window.
        """
        if not last_action_error or not self.game_history:
            return
        one_line = " ".join(str(last_action_error).split())
        self.game_history[-1]['action_error'] = one_line
        suffix = f"\nAction error: {one_line}"
        if self.game_history[-1].get('summary'):
            self.game_history[-1]['summary'] += suffix
        if self.step_summaries:
            self.step_summaries[-1] += suffix

    def get_action(self, obs: dict) -> tuple[str, dict]:
        print("\n" + "="*100)
        print(f"STEP {len(self.game_history)}")
        print("="*100)

        if hasattr(self, '_exp_args') and hasattr(self._exp_args, 'exp_dir'):
            current_step = len(self.game_history)
            if current_step == 0:
                pass

            screenshot_path = Path(self._exp_args.exp_dir) / f"screenshot_step_{current_step}.png"
            if obs.get('screenshot') is not None:
                pass

        web_text = obs['axtree_txt']
        url = obs.get('url', 'about:blank')
        # Error of the PREVIOUS action, reported by browsergym on this obs.
        last_action_error = (obs.get('last_action_error') or "").strip()
        print(f"URL: {url}")
        print(f"Task: {obs['goal']}")
        if last_action_error:
            print(f"Previous action error: {' '.join(last_action_error.split())}")

        self._record_previous_action_error(last_action_error)

        screenshot = None
        if hasattr(self.args, 'use_screenshot_action') and self.args.use_screenshot_action:
            screenshot = obs.get('screenshot')

        state_node = StateNode(state=web_text, instruction=obs['goal'])

        action, raw_llm_output = self.generate_action(
            state_node, url=url, screenshot=screenshot, last_action_error=last_action_error
        )

        reasoning = ""
        if isinstance(raw_llm_output, str):
             parsed = extract_json_from_response(raw_llm_output)
             reasoning = parsed.get('reasoning', '')

        ans_dict = {
            'think': reasoning,
            'action': action,
        }

        return action, ans_dict

    def _extract_action_reasoning(self, full_response, action):
        """Helper to get reasoning from JSON response."""
        if not full_response: return None
        try:
            if isinstance(full_response, str):
                resp = json.loads(full_response)
            else:
                resp = full_response
            
            for i in range(1, 10):
                if resp.get(f"option{i}") == action:
                    return resp.get(f"option{i}_reasoning")
            return resp.get("reasoning")
        except:
            return None

    def _add_to_game_history(self, state, action_record, full_response, url=None,
                             task_goal=None, summary=None, last_action_error=None,
                             action_generation_error=""):
        """Append one step. `action_record` is the dict from build_action_record().

        The legacy 'action' key still holds the raw action string so existing
        consumers (states.json, evaluators, run.py) keep working unchanged.
        """
        if isinstance(action_record, str):  # defensive: legacy call site
            action_record = build_action_record(action_record, state)

        entry = {
            "state": state,
            "full_response": full_response,
            "url": url,
            "task_goal": task_goal,
            "summary": summary,
            # error of the action taken at this step; filled in on the next step
            "action_error": "",
            # error raised while generating this action, if any
            "action_generation_error": action_generation_error,
        }
        entry.update(action_record)
        self.game_history.append(entry)

    def extract_quoted_numbers(self, text: str):
        pattern = r"'(\d+)'"
        return re.findall(pattern, text)
        
    def find_elements(self, text: str, tag: str = None, with_id: int = None):
        results = []
        pattern = r"\[(\d+)\]\s+(\w+)\s+'(.*?)'"
        for line in text.splitlines():
            match = re.match(pattern, line.strip())
            if match:
                node_id, node_tag, node_value = match.groups()
                node_id = int(node_id)
                if (tag is None or node_tag == tag) and (with_id is None or node_id == with_id):
                    results.append({
                        "id": node_id,
                        "tag": node_tag,
                        "value": node_value
                    })
        return results
