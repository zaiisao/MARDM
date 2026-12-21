"""Length-grouped contact prior evaluation, preserving the unpadded prior."""
import torch
from torch.nn import functional as F


def contact_prior_for_lengths(prior, text, geometry, sides, frames, lengths):
    lengths = torch.as_tensor(lengths, device=text.device, dtype=torch.long)
    if lengths.shape != (len(text),) or (lengths < 1).any() or (lengths > frames).any():
        raise ValueError("invalid contact lengths")
    if len(text) == 0:
        raise ValueError("empty contact batch")
    if bool((lengths == frames).all()):
        return prior(text, geometry, sides, frames)
    init = edge = None
    for length in lengths.unique().tolist():
        ix = (lengths == length).nonzero(as_tuple=True)[0]
        a, b = prior(text[ix], geometry[ix], sides[ix], length)
        if init is None:
            # Match the prior output dtype under autocast.
            init = a.new_empty((len(text), 7))
            edge = b.new_zeros((len(text), frames-1, 7, 7))
        init = init.index_copy(0, ix, a)
        edge = edge.index_copy(0, ix, F.pad(b, (0, 0, 0, 0, 0, frames-length)))
    return init, edge
