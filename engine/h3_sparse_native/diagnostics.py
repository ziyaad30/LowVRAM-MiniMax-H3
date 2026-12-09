"""Minimal timing context for the vendored native adapter."""
from contextlib import nullcontext
def stage(_name): return nullcontext()
