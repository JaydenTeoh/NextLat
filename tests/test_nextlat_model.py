"""CPU-only regression tests for the core NextLat modeling code.

Covers the packed-document position/attention-mask logic shared via
DocumentRelativePositions, the NextLatTransformer forward paths, the
NextLatDynamicsModel next-latent prediction head, and the two-stage
backward pass documented in NextLat.compute_loss. Everything runs on
CPU in milliseconds with a tiny config; no Fabric setup is required.
"""

import sys
from pathlib import Path

import torch

# Allow pytest to collect this file from a fresh clone without installing
# the repository as a package (same pattern as eval/eval_checkpoints.py).
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.model_nextlat import (
    NextLat,
    NextLatConfig,
    NextLatDynamicsModel,
    NextLatTransformer,
)


def make_config() -> NextLatConfig:
    return NextLatConfig(
        n_layer=1,
        n_embd=64,
        n_head=4,
        vocab_size=16,
        block_size=16,
        eos_token_id=0,
    )


def make_batch() -> torch.Tensor:
    # Packed documents: [A, B, C, EOS, D, E, F, G, H, EOS, I, J]
    return torch.tensor([[1, 2, 3, 0, 4, 5, 6, 7, 8, 0, 9, 10]])


def test_create_position_indices_packed_documents():
    model = NextLatTransformer(make_config())
    expected = torch.tensor([[1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2]])
    assert torch.equal(model.create_position_indices(make_batch()), expected)


def test_create_attention_mask_blocks_cross_document_attention():
    model = NextLatTransformer(make_config())
    mask = model.create_attention_mask(make_batch())
    assert mask.dtype == torch.bool
    assert mask.shape == (1, 12, 12)
    # A token after an EOS cannot attend into the previous document...
    assert not mask[0, 4, 0]
    # ...but can attend to the EOS that starts its own document.
    assert mask[0, 4, 3]
    # An EOS token cannot attend into the document before it.
    assert not mask[0, 3, 2]
    # Causality: no token attends to the future.
    assert not mask[0, 0, 1]
    # The diagonal is always visible, in every document.
    assert mask[0, 5, 5]
    assert mask[0, 11, 11]


def test_transformer_forward_shapes_and_loss():
    model = NextLatTransformer(make_config())
    batch = make_batch()

    logits = model(batch)
    assert logits.shape == (1, 12, 16)

    token_embeds, hidden_states = model(batch, return_hidden_states=True)
    assert token_embeds.shape == (1, 12, 64)
    assert hidden_states.shape == (1, 12, 64)

    loss = model(batch, targets=batch[:, 1:])
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_dynamics_model_preserves_shape_and_receives_gradients():
    dynamics = NextLatDynamicsModel(make_config())

    states = torch.randn(2, 64, requires_grad=True)
    embeds = torch.randn(2, 64, requires_grad=True)
    out = dynamics(states, embeds)
    assert out.shape == (2, 64)
    out.sum().backward()
    for name, param in dynamics.mlp.named_parameters():
        assert param.grad is not None, f"no gradient for {name}"

    # The head also operates on full (batch, seq_len, n_embd) tensors.
    seq_states = torch.randn(2, 5, 64)
    seq_embeds = torch.randn(2, 5, 64)
    assert dynamics(seq_states, seq_embeds).shape == (2, 5, 64)


def test_two_stage_backward_gradient_flow():
    """Replicates the two-stage backward in NextLat.compute_loss without Fabric."""
    model = NextLat(make_config())
    core = model.model
    batch = make_batch()
    inputs = batch
    targets = batch[:, 1:]
    curr_token_is_eos = inputs == model.config.eos_token_id
    nextlat_token_pred_mask = ~curr_token_is_eos[:, :-1]

    token_embeds, hidden_states = core(inputs, return_hidden_states=True)
    hidden_states_det = hidden_states.detach()
    hidden_states_det.requires_grad_()
    token_embeds_det = token_embeds.detach()
    token_embeds_det.requires_grad_()

    ntp_loss, total_mse_loss, total_kl_loss, _ = model._nextlat_compute_losses(
        hidden_states_det,
        token_embeds_det,
        targets,
        nextlat_token_pred_mask,
        curr_token_is_eos,
    )
    loss = (
        ntp_loss
        + model.config.lambda_mse * total_mse_loss
        + model.config.lambda_kl * total_kl_loss
    )

    # Stage 1: backprop the NextLat losses on the detached activations.
    loss.backward()
    assert core.lm_head.weight.grad is not None
    for name, param in core.dynamics_model.named_parameters():
        assert param.grad is not None, f"no gradient for {name}"
    assert hidden_states_det.grad is not None
    assert token_embeds_det.grad is not None

    # Stage 2: push the accumulated activation gradients through the trunk.
    combined_emb = torch.cat([hidden_states, token_embeds], dim=0)
    combined_grad = torch.cat(
        [hidden_states_det.grad, token_embeds_det.grad], dim=0
    )
    combined_emb.backward(gradient=combined_grad)
    assert core.token_embedding.weight.grad is not None
    for name, param in core.transformer.blocks.named_parameters():
        assert param.grad is not None, f"no gradient for {name}"
