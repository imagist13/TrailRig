"""Python agent sidecar for the Go sandbox workers.

The sidecar owns everything the Go control plane and workers deliberately do
not know: model sampling, per-session exchange capture, harness configuration,
reward scoring and the ``HarnessRun`` record. Workers execute only the opaque
``LaunchPlan`` it returns.
"""

from trailrig.agent.plans import build_launch_plan, validate_result_file
from trailrig.agent.server import AgentSidecar

__all__ = ["AgentSidecar", "build_launch_plan", "validate_result_file"]
