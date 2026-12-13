"""SeatOccupancyAI shared library.

The research is developed and explained in the notebooks; functions that are
needed by more than one notebook *and* by the application live here so that the
notebooks and the app run exactly the same logic (reproducibility).
"""
from .config import load_config, project_root, resolve

__all__ = ["load_config", "project_root", "resolve"]
