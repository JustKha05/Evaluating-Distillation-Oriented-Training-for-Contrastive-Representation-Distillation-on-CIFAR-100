import torch


def topk_counts(logits, targets):
    if logits.ndim != 2 or logits.shape[1] < 5 or not torch.isfinite(logits).all():
        raise ValueError('Expected finite logits for at least five classes')
    matches = logits.topk(5, dim=1).indices.eq(targets[:, None])
    return int(matches[:, 0].sum()), int(matches.any(dim=1).sum()), targets.numel()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    one = five = count = 0
    ce = 0.
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(image=x)
        a, b, n = topk_counts(logits, y)
        one += a
        five += b
        count += n
        ce += float(torch.nn.functional.cross_entropy(logits, y, reduction='sum'))
    if not count:
        raise ValueError('Empty evaluation dataset')
    return dict(top1=100 * one / count, top5=100 * five / count, ce=ce / count, n=count)
