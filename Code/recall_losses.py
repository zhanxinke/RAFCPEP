"""Weighted BCE with optional training-batch ranking or soft Tversky terms.

These are explicit custom auxiliary objectives for this CPP classifier, not
reproductions of the RankNet architecture or a segmentation architecture.
"""
import torch
from torch import nn
from torch.nn import functional as F


def pairwise_term(logits, targets, margin=.5, hard_negative_count=8):
    positive=logits[targets>.5]
    negative=logits[targets<=.5]
    if not positive.numel() or not negative.numel():
        return logits.sum()*0
    negative=negative.topk(min(hard_negative_count,negative.numel())).values
    return F.softplus(margin+negative[None,:]-positive[:,None]).mean()


def tversky_term(logits,targets,alpha=.3):
    probabilities=logits.sigmoid()
    tp=(probabilities*targets).sum()
    fp=(probabilities*(1-targets)).sum()
    fn=((1-probabilities)*targets).sum()
    return 1-(tp+1e-6)/(tp+alpha*fp+(1-alpha)*fn+1e-6)


class RecallCompositeLoss(nn.Module):
    def __init__(self,base,kind='none',weight=0.,margin=.5,hard_negative_count=8,alpha=.3):
        super().__init__()
        self.base,self.kind,self.weight=base,kind,weight
        self.margin,self.hard_negative_count,self.alpha=margin,hard_negative_count,alpha
        if kind not in {'none','pairwise','tversky'} or weight<0 or not 0<alpha<1 or hard_negative_count<1:
            raise ValueError('Invalid recall auxiliary objective')

    def forward(self,logits,targets):
        loss=self.base(logits,targets)
        if self.kind=='none' or self.weight==0:return loss
        auxiliary=(pairwise_term(logits,targets,self.margin,self.hard_negative_count) if self.kind=='pairwise'
                   else tversky_term(logits,targets,self.alpha))
        return loss+self.weight*auxiliary
