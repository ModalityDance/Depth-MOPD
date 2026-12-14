# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Mean supervision over chosen layers, with the native final loss as one arm."""
import torch


def selected_layer_opd_losses(final_loss, auxiliary_losses, selected, auxiliary_layers, final_block, num_selected_layers=None):
    expected_count = len(selected) if num_selected_layers is None else int(num_selected_layers)
    if expected_count < 2 or len(selected) != expected_count or len(set(selected)) != expected_count:
        raise ValueError(f"selected-only OPD requires {expected_count} distinct selected blocks")
    expected = [layer for layer in selected if layer != final_block]
    if list(auxiliary_layers) != expected or auxiliary_losses.numel() != len(expected):
        raise ValueError("auxiliary readouts must exclude native final and match selected order")
    if final_block in selected and final_loss is None:
        raise ValueError("selected final requires its native OPD loss")
    losses = []
    for layer in selected:
        losses.append(final_loss if layer == final_block else auxiliary_losses[expected.index(layer)])
    return torch.stack(losses)
