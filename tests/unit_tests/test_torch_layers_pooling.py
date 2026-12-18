import torch

from fuxictr.pytorch.layers import MaskedAveragePooling


def test_masked_average_excludes_padding_from_output_and_gradient():
    embeddings = torch.tensor([[[2., 4.], [8., 6.], [4., 2.]],
                               [[1., 2.], [3., 4.], [5., 6.]]], requires_grad=True)
    mask = torch.tensor([[True, False, True], [False, False, False]])

    pooled = MaskedAveragePooling()(embeddings, mask)
    torch.testing.assert_close(pooled, torch.tensor([[3., 3.], [0., 0.]]))
    pooled.sum().backward()
    torch.testing.assert_close(embeddings.grad, torch.tensor([[[0.5, 0.5], [0., 0.], [0.5, 0.5]],
                                                              [[0., 0.], [0., 0.], [0., 0.]]]))


def test_masked_average_counts_nonzero_vectors_with_zero_sum():
    embeddings = torch.tensor([[[2., -2.], [0., 0.], [4., 2.]]])
    pooled = MaskedAveragePooling()(embeddings)
    torch.testing.assert_close(pooled, torch.tensor([[3., 0.]]))
