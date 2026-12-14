import pytest
import torch
from verl.utils.expertalign_router import expertalign_route_log_probs

def test_cosine_routing_weights_only_positive_alignment():
    student = torch.tensor([[[2.0, 0.0]]])
    base = torch.tensor([[[0.0, 0.0]]])
    teachers = torch.tensor([
        [[[1.0, 0.0]]],
        [[[3.0, 0.0]]],
    ])
    routed, weights, alignment, _ = expertalign_route_log_probs(student, teachers, base)
    assert weights[:, 0, 0].tolist() == pytest.approx([0.0, 1.0])
    assert alignment[:, 0, 0].tolist() == pytest.approx([0.0, 1.0])
    assert routed[0, 0].tolist() == pytest.approx([3.0, 0.0])


def test_no_retained_teacher_returns_student_for_zero_advantage():
    student = torch.tensor([[[2.0, 2.0]]])
    base = torch.zeros_like(student)
    teachers = torch.tensor([
        [[[1.0, 0.0]]],
        [[[0.0, 1.0]]],
    ])
    routed, weights, _, _ = expertalign_route_log_probs(student, teachers, base)
    assert torch.count_nonzero(weights) == 0
    torch.testing.assert_close(routed, student)


def test_shape_validation():
    with pytest.raises(ValueError):
        expertalign_route_log_probs(torch.zeros(1, 1, 2), torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 2))


def test_probability_weighted_direction_ignores_constant_candidate_shifts():
    student = torch.tensor([[[-.2, -2., -4.]]])
    base = student - torch.tensor([[[.1, -.2, .3]]])
    teachers = torch.stack([student + torch.tensor([[[.4, -.3, .1]]]),
                            student + torch.tensor([[[.2, .1, -.4]]])])
    _, weights, _, _ = expertalign_route_log_probs(
        student, teachers, base, weighting="probability_weighted_direction")
    shifted = teachers + torch.tensor([5., -3.]).view(2, 1, 1, 1)
    target, shifted_weights, _, _ = expertalign_route_log_probs(
        student, shifted, base, weighting="probability_weighted_direction")
    torch.testing.assert_close(weights, shifted_weights, atol=1e-6, rtol=1e-5)
    # The target is still an average of ORIGINAL log-probs, not renormalized.
    torch.testing.assert_close(target, (weights.unsqueeze(-1) * shifted).sum(0))
