"""Positional embedding and patch-masking helpers used by the DiT model."""

import torch
import torch.nn as nn


def indices_to_mask(mask_indices, L):
    """Convert indices to binary mask keeping it's orders.
    Args:
        masks_indices (tensor): The indices of masked patches. shape of (B, M), where M is the number of masked patches.
        L (int): The total number of patches.
    Returns:
        mask (tensor): The binary mask. shape of (B, L), where L is the number of patches.
    """
    B, M = mask_indices.shape
    masks = torch.zeros(B, L, device=mask_indices.device, dtype=torch.long)
    for b in range(B):
        for order, idx in enumerate(mask_indices[b]):
            masks[b, idx] = order + 1
    masks = (masks != 0)
    return masks.bool()

def mask_to_indices(masks):
    """Convert binary mask to indices keeping it's orders.
    Args:
        masks (tensor): The binary mask. shape of (B, L), where L is the number of patches.
    Returns:
        mask_indices (tensor): The indices of masked patches. shape of (B, M), where M is the number of masked patches.
    """
    B, L = masks.shape

    masks = masks.long()
    mask_indices_list = []
    for b in range(B):
        row = masks[b]
        nonzero_positions = torch.nonzero(row, as_tuple=False).squeeze(1)
        order_values = row[nonzero_positions]
        _, sorted_idx = torch.sort(order_values)
        sorted_positions = nonzero_positions[sorted_idx]
        mask_indices_list.append(sorted_positions)

    mask_indices = torch.stack(mask_indices_list, dim=0)

    return mask_indices

def get_unmasked_indices(masked_indices, L):
    mask = indices_to_mask(masked_indices, L)
    inv_mask = ~mask
    unmasked_indices = mask_to_indices(inv_mask)
    return unmasked_indices

class PosEmbedding(nn.Module):
    def __init__(self, emb_size, num_tokens):
        super().__init__()
        self.emb_size = emb_size
        self.resolution = num_tokens
        self.pos_embedding = nn.Parameter(torch.randn(num_tokens, emb_size))  # (L, d)

    def forward(self, x: torch.Tensor, apply_indices=None) -> torch.Tensor:
        B, _, C = x.shape
        if apply_indices is not None:
            pos_embed = self.pos_embedding.unsqueeze(0).repeat(B, 1, 1)  # (B, L, d)
            x = x + torch.gather(pos_embed, 1, apply_indices.unsqueeze(-1).expand(-1, -1, C))
        else:
            x = x + self.pos_embedding
        return x
