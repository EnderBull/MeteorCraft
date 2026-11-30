"""Compatibility import for archived viewport diagnostics."""
import sys
from meteor_align import viewport_renderer

sys.modules[__name__] = viewport_renderer
