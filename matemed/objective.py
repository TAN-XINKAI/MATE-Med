"""Label-anchored cross-expression transfer. All inputs use candidate-specific prefixes."""
import torch
import torch.nn.functional as F

def calibrate(first, full):
    """Compute on training examples only. torch.quantile interpolates even samples."""
    if first.shape != full.shape or not (torch.isfinite(first).all() and torch.isfinite(full).all()):
        raise ValueError("Expected paired finite margins")
    scale = first.detach().float().abs().quantile(.5) / full.detach().float().abs().quantile(.5)
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("A nonzero median is required")
    return scale.item()

def asymmetric(margins, threshold=.25, cap=3., bidirectional=False):
    """Batch by two expressions. Gate strictly above threshold."""
    if margins.ndim != 2 or margins.shape[1] != 2:
        raise ValueError("Expected one pair per row")
    ref = margins.amax(1,keepdim=True)
    if not bidirectional:
        ref = ref.detach()
    gap = F.relu(ref.clamp_max(cap)-margins) * (ref > threshold)
    return F.smooth_l1_loss(gap, torch.zeros_like(gap))

def objective(logp, lengths, ordinary_ce, arm="F", scale=3.686196804046631):
    """logp[B,2,K,T] contains token log probabilities. Gold is first.
    lengths[B,2,K] includes EOS. Right padding is ignored. K >= 2.
    ordinary_ce is the batch mean of per-answer mean token losses.
    """
    if logp.ndim!=4 or logp.shape[1]!=2 or logp.shape[2]<2 or logp.shape[:-1]!=lengths.shape:
        raise ValueError("Invalid batch, view, candidate or length dimension")
    if (lengths<2).any() or (lengths>logp.shape[-1]).any():
        raise ValueError("Need at least one answer token and EOS")
    pos=torch.arange(logp.shape[-1], device=logp.device)
    x=logp.float().masked_fill(pos>=lengths.unsqueeze(-1),0.)
    gold_ce=-(x[:,:,0].sum(-1)/lengths[:,:,0]).mean()
    score=x.masked_fill(pos>=(lengths-1).unsqueeze(-1),0.).sum(-1)/(lengths-1)
    score=x[...,0] if arm=="D" else scale*score
    d=score[:,:,0]-score[:,:,1:].amax(-1)
    if arm=="C":
        aux=x.new_zeros(())
    elif arm=="J":
        lp=score.log_softmax(-1)
        aux=.5*((lp[:,0].exp()-lp[:,1].exp())*(lp[:,0]-lp[:,1])).sum(-1).mean()
    elif arm in ("D","F","V"):
        aux=asymmetric(d,bidirectional=(arm=="V"))
    else:
        raise ValueError("Use C, D, J, V or F")
    return .75*ordinary_ce + .25*(gold_ce+.15*aux), d, aux
