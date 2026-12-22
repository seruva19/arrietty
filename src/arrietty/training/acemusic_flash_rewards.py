"""Compatibility alias for the shared rewards module."""

import sys

from arrietty.training import rewards

sys.modules[__name__] = rewards
