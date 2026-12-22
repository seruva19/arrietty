"""Compatibility alias for the shared preference_io module."""

import sys

from arrietty.training import preference_io

sys.modules[__name__] = preference_io
