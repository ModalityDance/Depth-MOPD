# Copyright 2026 MOPD-Layerwise contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Checkpointable EMA layer selection, independent of model and GPU runtime."""
import json
import math
import os
from pathlib import Path


class LayerSelector:
    def __init__(self, candidates, num_selected=3, beta=0.9, deepest_first=False, initial_layers=None):
        self.candidates = tuple(candidates)
        self.num_selected = int(num_selected)
        self.beta = float(beta)
        self.deepest_first = bool(deepest_first)
        self.initial_layers = sorted(initial_layers or [])
        if len(set(self.candidates)) != len(self.candidates) or len(self.candidates) < self.num_selected:
            raise ValueError("Specify unique candidates and at least num_selected layers")
        if self.num_selected < 2 or not 0 <= self.beta < 1:
            raise ValueError("Selection requires >=2 layers and beta in [0,1)")
        self.num_exploration = 1
        if self.num_selected <= self.num_exploration:
            raise ValueError("Adaptive selection requires at least one exploitation slot")
        if self.initial_layers and (len(self.initial_layers) != self.num_selected
                                   or len(set(self.initial_layers)) != self.num_selected
                                   or not set(self.initial_layers) <= set(self.candidates)):
            raise ValueError("Initial layers must be num_selected unique candidate layers")
        self.scores = dict.fromkeys(self.candidates, 0.0)
        self.visits = dict.fromkeys(self.candidates, 0)
        self.selected = []

    def select(self):
        # Override only the first update; all subsequent tie/exploration rules stay unchanged.
        if self.initial_layers and not any(self.visits.values()):
            self.selected = list(self.initial_layers)
            for layer in self.selected:
                self.visits[layer] += 1
            return list(self.selected)
        tie = (lambda layer: -layer) if self.deepest_first else (lambda layer: layer)
        explore = sorted(self.candidates, key=lambda layer: (self.visits[layer], tie(layer)))[:self.num_exploration]
        remaining = [layer for layer in self.candidates if layer not in explore]
        exploit = sorted(remaining, key=lambda layer: (-self.scores[layer], self.visits[layer], tie(layer)))
        self.selected = sorted([*explore, *exploit[:self.num_selected - self.num_exploration]])
        for layer in self.selected:
            self.visits[layer] += 1
        return list(self.selected)

    def update(self, metrics):
        for slot, layer in enumerate(self.selected):
            value = metrics.get(f"actor/layerwise_opd_loss_slot_{slot}")
            if value is None:
                continue
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("Nonfinite selector score")
            self.scores[layer] = self.beta * self.scores[layer] + (1.0 - self.beta) * value
            metrics[f"training/dynamic_layer_{slot}"] = float(layer)
            metrics[f"training/dynamic_layer_score_{layer}"] = self.scores[layer]
            metrics[f"training/dynamic_layer_visits_{layer}"] = float(self.visits[layer])

    def state_dict(self):
        state = dict(version=1, candidates=list(self.candidates), num_selected=self.num_selected,
                    beta=self.beta, deepest_first=self.deepest_first, scores=dict(self.scores),
                    visits=dict(self.visits), selected=list(self.selected))
        if self.initial_layers:
            state['initial_layers'] = list(self.initial_layers)
        return state

    def load_state_dict(self, state):
        if state.get("strategy", "adaptive") != "adaptive":
            raise ValueError("Layer selector checkpoint strategy differs")
        expected = self.state_dict()
        for key in ["version", "candidates", "num_selected", "beta", "deepest_first"]:
            if state.get(key) != expected[key]:
                raise ValueError(f"Layer selector checkpoint configuration differs: {key}")
        if state.get('initial_layers', []) != self.initial_layers:
            raise ValueError("Layer selector checkpoint configuration differs: initial_layers")
        scores = {int(k): float(v) for k, v in state["scores"].items()}
        visits = {int(k): v for k, v in state["visits"].items()}
        if set(scores) != set(self.candidates) or set(visits) != set(self.candidates):
            raise ValueError("Layer selector checkpoint candidates differ")
        if any(not math.isfinite(v) for v in scores.values()):
            raise ValueError("Nonfinite checkpoint scores")
        if any(type(v) is not int or v < 0 for v in visits.values()):
            raise ValueError("Invalid checkpoint visit counts")
        selected = state["selected"]
        if selected and (len(selected) != self.num_selected or len(set(selected)) != len(selected)
                         or not set(selected) <= set(self.candidates)):
            raise ValueError("Invalid checkpoint selection")
        self.scores, self.visits, self.selected = scores, visits, list(selected)

    def save(self, path):
        path = Path(path)
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.state_dict(), indent=2) + "\n")
        temporary.replace(path)

    def load(self, path):
        path = Path(path)
        if not path.is_file():
            raise ValueError(f"Dynamic checkpoint has no selector state: {path}. "
                             "Recover its state from the original training log before resuming; "
                             "selection history must not silently reset.")
        self.load_state_dict(json.loads(path.read_text()))
