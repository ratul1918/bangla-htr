"""
Configuration re-export module for backward compatibility.
All settings are defined in src/config.py (the single source of truth).
"""

# Re-export everything from the canonical config
from src.config import *  # noqa: F401,F403
