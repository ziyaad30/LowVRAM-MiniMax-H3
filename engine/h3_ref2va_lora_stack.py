"""Composition of REF2V Turbo and sparse Mystic REF2VA adapters."""
from __future__ import annotations

import torch


class H3Ref2VALoRABlock:
    """Apply both adapters additively to the same transformer projections."""

    def __init__(self, turbo_block=None, mystic_block=None):
        self.turbo_block = turbo_block
        self.mystic_block = mystic_block
        self.print_diagnostics = False

    def add_qkv(self, x, output):
        if self.turbo_block is not None:
            self.turbo_block.add_qkv(x, output)
        if self.mystic_block is not None:
            self.mystic_block.add_qkv(x, output)
        return output

    def add_linear(self, name, x, output):
        if self.turbo_block is not None:
            self.turbo_block.add_linear(name, x, output)
        if self.mystic_block is not None:
            self.mystic_block.add_linear(name, x, output)
        return output


class H3Ref2VALoRAStack:
    """One runtime interface for independently validated Turbo + Mystic LoRAs."""

    def __init__(self, turbo=None, mystic=None):
        if turbo is None and mystic is None:
            raise ValueError("At least one REF2VA LoRA must be configured.")
        self.turbo = turbo
        self.mystic = mystic

    def summary(self):
        return {
            "turbo": self.turbo.summary() if self.turbo else None,
            "mystic": self.mystic.summary() if self.mystic else None,
            "composition": "additive; independent strengths",
        }

    def load_block(self, scope, index, device):
        turbo_block = self.turbo.load_block(scope, index, device) if self.turbo else None
        mystic_block = self.mystic.load_block(scope, index, device) if self.mystic else None
        block = H3Ref2VALoRABlock(turbo_block, mystic_block)
        if self.turbo is not None and scope == "blocks" and int(index) in (0, 10):
            print(
                f"[REF2VA LoRA] Combined block {index}: "
                f"Turbo={'on' if turbo_block else 'off'}, "
                f"Mystic={'on' if mystic_block else 'off'}",
                flush=True,
            )
        return block

    def load_global(self, target, device):
        # The Turbo adapter has no global patch/head factors in this schema.
        if self.mystic is None:
            return None
        return self.mystic.load_global(target, device)
