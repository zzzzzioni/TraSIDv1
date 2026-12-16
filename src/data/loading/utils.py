"""Utilities for data processing."""
from collections import defaultdict
from typing import Dict, List
import torch


def pad_or_trim_sequence(
    padded_sequence: torch.Tensor, sequence_length: int, padding_token: int = 0
) -> torch.Tensor:
    """Pad or trim the input sequence to the desired length."""

    # truncation
    if padded_sequence.size(1) > sequence_length:
        bs, seq = padded_sequence.shape
        arange0 = torch.arange(seq, device=padded_sequence.device).repeat((bs, 1))
        mask = padded_sequence == padding_token
        # gets the len before padding
        lengths = seq - mask.sum(1)
        # shifts only for sequences longer than max_len
        shift = torch.clamp(lengths - sequence_length, min=0).unsqueeze(1)
        # rotate the indexes so we can trim just the last ones
        final_idx = (arange0 + shift) % seq
        rotated = torch.gather(padded_sequence, 1, final_idx)
        # get just the max len
        padded_sequence = rotated[:, :sequence_length]

    # additional padding
    if padded_sequence.size(1) < sequence_length:
        padding_tensor = (
            padding_token
            * torch.ones(
                (padded_sequence.shape[0], sequence_length - padded_sequence.size(1))
            ).long()
        )
        padded_sequence = torch.cat([padded_sequence, padding_tensor], dim=-1)
    return padded_sequence
def combine_list_of_tensor_dicts(
    list_of_dicts: List[Dict[str, torch.Tensor]]
) -> Dict[str, List[torch.Tensor]]:
    batch = defaultdict(list)
    for sequence in list_of_dicts:
        for field_name, field_sequence in sequence.items():
            batch[field_name].append(field_sequence)
    return batch
