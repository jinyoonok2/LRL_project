"""LRL extensions layered on top of the pinned MolmoSpaces package."""

import resource

# Native simulator crashes produced multi-GiB files in the quota-limited checkout.
# Keep text tracebacks while preventing LRL processes and their children from
# writing binary core dumps. Leave the hard limit unchanged.
_core_soft_limit, _core_hard_limit = resource.getrlimit(resource.RLIMIT_CORE)
if _core_soft_limit != 0:
    resource.setrlimit(resource.RLIMIT_CORE, (0, _core_hard_limit))
