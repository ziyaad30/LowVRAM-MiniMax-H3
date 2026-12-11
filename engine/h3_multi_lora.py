"""Composition layer for independently loaded MiniMax-H3 FL2VA adapters."""
from __future__ import annotations


class H3NoOpBlock:
    """No-op adapter for scopes absent from a particular checkpoint."""
    print_diagnostics = False

    @staticmethod
    def add_qkv(x, output):
        return output

    @staticmethod
    def add_linear(name, x, output):
        return output


class H3CombinedBlock:
    """Adds two adapter deltas to the same streamed H3 projections."""

    def __init__(self, turbo_block=None, mystic_block=None):
        self.turbo_block = turbo_block
        self.mystic_block = mystic_block
        self._print_diagnostics = False

    @property
    def print_diagnostics(self):
        return self._print_diagnostics

    @print_diagnostics.setter
    def print_diagnostics(self, value):
        self._print_diagnostics = bool(value)
        for block in (self.turbo_block, self.mystic_block):
            if block is not None:
                block.print_diagnostics = self._print_diagnostics

    def add_qkv(self, x, output):
        for block in (self.turbo_block, self.mystic_block):
            if block is not None:
                block.add_qkv(x, output)
        return output

    def add_linear(self, name, x, output):
        for block in (self.turbo_block, self.mystic_block):
            if block is not None:
                block.add_linear(name, x, output)
        return output


class H3CombinedGlobal:
    """Compose global audio adapter deltas without merging their weights."""

    def __init__(self, *adapters):
        self.adapters = tuple(adapter for adapter in adapters if adapter is not None)

    def add(self, x, output):
        for adapter in self.adapters:
            adapter.add(x, output)
        return output


class H3CombinedLoRA:
    """Loads active block factors and composes global audio adapters."""

    def __init__(self, turbo, mystic):
        if turbo is None and mystic is None:
            raise ValueError("At least one H3 LoRA adapter is required.")
        self.turbo = turbo
        self.mystic = mystic

    def load_block(self, scope, index, device):
        turbo_block = (
            self.turbo.load_block(scope, index, device)
            if self.turbo is not None else None
        )
        mystic_block = (
            self.mystic.load_block(scope, index, device)
            if self.mystic is not None and scope == "blocks" else None
        )
        if turbo_block is None and mystic_block is None:
            if scope == "token_refiner" and self.mystic is not None:
                return H3NoOpBlock()
            raise RuntimeError(f"No adapter available for H3 block {scope}:{index}")
        if turbo_block is None:
            return mystic_block
        if mystic_block is None:
            return turbo_block
        return H3CombinedBlock(turbo_block, mystic_block)

    def load_global(self, target, device="cpu"):
        adapters = []
        for adapter in (self.turbo, self.mystic):
            if adapter is not None and callable(getattr(adapter, "load_global", None)):
                value = adapter.load_global(target, device)
                if value is not None:
                    adapters.append(value)
        if not adapters:
            return None
        return adapters[0] if len(adapters) == 1 else H3CombinedGlobal(*adapters)

    def summary(self):
        adapters = {}
        if self.turbo is not None:
            adapters["turbo"] = self.turbo.summary()
        if self.mystic is not None:
            adapters["mystic_v5"] = {
                "status": "validated_and_loaded",
                "file": self.mystic.path.name,
                "tensor_count": self.mystic.tensor_count,
                "transformer_blocks": self.mystic.block_count,
                "global_audio_targets": self.mystic.global_targets,
                "rank": 16,
                "alpha_assumption": "alpha=rank=16; no alpha tensors; training metadata ignored",
                "strength": self.mystic.strength,
                "gate_value_order": "checkpoint order preserved",
            }
        return {"status": "both_adapters_configured", "adapters": adapters}
