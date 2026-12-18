import os
import sys

if os.environ.get("CKPT_PLAN_PROBE"):
    from torch.distributed.checkpoint.default_planner import DefaultSavePlanner

    original = DefaultSavePlanner.create_local_plan

    def create_local_plan(self):
        plan = original(self)
        print(
            f"CKPT_PLAN_PROBE key={self._cached_plans_key} usable={plan.usable} items={len(plan.items)}",
            file=sys.stderr,
            flush=True,
        )
        return plan

    DefaultSavePlanner.create_local_plan = create_local_plan
