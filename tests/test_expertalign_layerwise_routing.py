import torch

from verl.utils.expertalign_router import expertalign_route_layerwise_log_probs
from verl.utils.layerwise_opd import masked_layerwise_opd_policy_losses_from_log_probs


def test_layers_select_different_experts_and_fallback_has_zero_gradient():
    # First two layers select different teachers; the last has no survivor.
    student = torch.tensor([[[[2., 0.]], [[0., 2.]], [[2., 2.]]]], requires_grad=True)
    teachers = torch.tensor([
        [[[[3., 0.]], [[0., 1.]], [[1., 0.]]]],
        [[[[1., 0.]], [[0., 3.]], [[0., 1.]]]],
    ])
    target, weights = expertalign_route_layerwise_log_probs(student, teachers, torch.zeros_like(student))
    torch.testing.assert_close(weights[:, 0, :, 0], torch.tensor([[1., 0., 0.], [0., 1., 0.]]))
    torch.testing.assert_close(target[0, 2], student.detach()[0, 2])
    assert not target.requires_grad
    loss = masked_layerwise_opd_policy_losses_from_log_probs(target, student, torch.ones(1, 1))
    loss.mean().backward()
    assert student.grad[0, :2].abs().sum() > 0
    assert torch.count_nonzero(student.grad[0, 2]) == 0


def test_control_position_mask_preserves_exclusions_and_denominator():
    student = torch.tensor([[[[2., 0.], [2., 0.]]]], requires_grad=True)
    teachers = torch.tensor([[[[[3., 0.], [3., 0.]]]], [[[[1., 0.], [1., 0.]]]]])
    target, _ = expertalign_route_layerwise_log_probs(student, teachers, torch.zeros_like(student))
    mask = torch.tensor([[1., 0.]])
    loss = masked_layerwise_opd_policy_losses_from_log_probs(target, student, mask)
    expected = masked_layerwise_opd_policy_losses_from_log_probs(target[:, :, :1], student[:, :, :1], torch.ones(1, 1))
    torch.testing.assert_close(loss, expected)
    loss.sum().backward()
    assert torch.count_nonzero(student.grad[:, :, 1]) == 0
