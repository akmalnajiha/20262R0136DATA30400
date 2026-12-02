import torch
import torch.nn.functional as F

def hard_negative_loss(q, p, ids, temperature):
    logits = q @ p.T / temperature
    flat = [x for group in ids for x in group]
    mask = torch.tensor(
        [[x == group[0] for x in flat] for group in ids],
        device=logits.device, dtype=torch.bool
    )
    positives = logits.masked_fill(~mask, float("-inf"))
    loss = (logits.logsumexp(1) - positives.logsumexp(1)).mean()
    accuracy = mask.gather(1, logits.argmax(1, keepdim=True)).float().mean()
    return loss, accuracy
