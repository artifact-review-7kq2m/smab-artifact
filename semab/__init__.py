"""
SEMAB: A memory and reasoning system for AI agents
"""

try:
    from .bank import SEMAB
except ImportError:
    SEMAB = None

try:
    from .memory import MemoryBackend, JSONMemoryBackend
except ImportError:
    MemoryBackend = None
    JSONMemoryBackend = None

__all__ = ['SEMAB', 'MemoryBackend', 'JSONMemoryBackend']
