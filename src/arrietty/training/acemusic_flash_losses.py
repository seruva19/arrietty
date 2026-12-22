"""Compatibility alias for the shared flow_losses module."""

import sys

from arrietty.training import flow_losses

sys.modules[__name__] = flow_losses
