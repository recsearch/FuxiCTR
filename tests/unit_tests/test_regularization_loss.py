import torch
import torch.nn as nn

from fuxictr.pytorch.layers import FeatureEmbeddingDict
from fuxictr.pytorch.models.rank_model import BaseModel


class _DummyEmbeddingDict(FeatureEmbeddingDict):
    """Minimal FeatureEmbeddingDict subclass for unit testing regularization_loss."""

    def __init__(self, weight: torch.Tensor):
        nn.Module.__init__(self)
        self.embedding_layers = nn.ModuleDict({"f1": nn.Embedding.from_pretrained(weight, freeze=False)})


class _DummyRankModel(BaseModel):
    def __init__(self, emb_weight: torch.Tensor, net_weight: torch.Tensor, emb_reg, net_reg):
        nn.Module.__init__(self)
        self._embedding_regularizer = emb_reg
        self._net_regularizer = net_reg
        self.emb = _DummyEmbeddingDict(emb_weight)
        # Ensure exact type match with FeatureEmbeddingDict as checked in BaseModel.regularization_loss
        self.emb.__class__ = FeatureEmbeddingDict
        self.linear = nn.Linear(net_weight.shape[1], net_weight.shape[0], bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(net_weight)


def test_regularization_loss_fp16_avoids_overflow_and_matches_fp32():
    torch.manual_seed(0)
    emb_fp16 = (torch.randn(50000, 32) * 0.3).half()
    net_fp16 = (torch.randn(1024, 256) * 0.3).half()

    model_fp16 = _DummyRankModel(emb_fp16.clone(), net_fp16.clone(), emb_reg=1e-7, net_reg=1e-7)
    model_fp16.linear.weight.data = net_fp16.clone()
    model_fp32 = _DummyRankModel(emb_fp16.float(), net_fp16.float(), emb_reg=1e-7, net_reg=1e-7)

    reg_fp16 = model_fp16.regularization_loss()
    reg_fp32 = model_fp32.regularization_loss()

    assert reg_fp16.dtype == torch.float32
    assert torch.isfinite(reg_fp16)
    assert torch.allclose(reg_fp16, reg_fp32, rtol=1e-4, atol=1e-7)

    reg_fp16.backward()
    for p in model_fp16.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_regularization_loss_bf16_and_disabled():
    torch.manual_seed(1)
    emb_bf16 = (torch.randn(4096, 16) * 0.2).bfloat16()
    net_bf16 = (torch.randn(64, 16) * 0.2).bfloat16()

    model_bf16 = _DummyRankModel(emb_bf16.clone(), net_bf16.clone(), emb_reg="l2(1e-7)", net_reg="l1(1e-6)")
    model_bf16.linear.weight.data = net_bf16.clone()
    model_fp32 = _DummyRankModel(emb_bf16.float(), net_bf16.float(), emb_reg="l2(1e-7)", net_reg="l1(1e-6)")

    reg_bf16 = model_bf16.regularization_loss()
    reg_fp32 = model_fp32.regularization_loss()

    assert reg_bf16.dtype == torch.float32
    assert torch.isfinite(reg_bf16)
    assert torch.allclose(reg_bf16, reg_fp32, rtol=1e-4, atol=1e-7)

    # Disabled regularizers still return 0
    model_none = _DummyRankModel(emb_bf16.float(), net_bf16.float(), emb_reg=0, net_reg=0)
    assert model_none.regularization_loss() == 0
