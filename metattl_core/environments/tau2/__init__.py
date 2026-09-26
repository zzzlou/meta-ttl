"""Tau2 text-mode Meta-TTL environment.

One Tau2MetaEnv step = one full tau2 episode (Option A: tau2's own orchestrator
runs the conversation; the meta-agent only supplies guidance). See
``meta_tau2_env`` and ``tau2_agent.tau2_episode``.
"""

from metattl_core.environments.tau2.meta_tau2_env import Tau2MetaEnv

__all__ = ["Tau2MetaEnv"]
