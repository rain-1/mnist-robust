import torch


def robust_cross_entropy(upper_margins):
    zero = torch.zeros_like(upper_margins[:, :1])
    return torch.logsumexp(torch.cat((zero, upper_margins), dim=1), dim=1).mean()
