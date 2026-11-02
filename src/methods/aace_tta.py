"""
AACE-TTA (this project): SAR with the SAM perturbation chosen by the AACE loss
on the model's own pseudo-labels instead of by the entropy.

Per batch (everything except step 2 is SAR's code, inherited unchanged):
  1. forward; reliable samples = entropy < E_0; pseudo-labels y_hat = argmax (no gradient)
  2. g = grad of AACE(logits, y_hat) on the reliable samples;  theta + eps, eps = -rho * g / ||g||
  3. entropy at theta + eps (reliable samples, filtered again) -> gradient
  4. restore theta, SGD step; EMA of the loss -> model recovery

AACE is only ever used to pick the perturbation direction: the update itself
stays unsupervised entropy minimisation. Descending AACE moves the model away
from y_hat (sign -1, as p.sub_ in third_party/AACE/sam.py), towards a worse
nearby point - which is what SAM needs. Its gradient grows with confidence,
where the entropy gradient that SAR uses vanishes.
"""
from src.losses.aace import aace
from src.methods.sar import SAR


class AACETTA(SAR):
    sam_sign = -1                                      # descend AACE

    def perturbation_loss(self, logits, ent, reliable):
        y_hat = logits.argmax(1).detach()              # pseudo-labels
        return aace(logits[reliable], y_hat[reliable]).mean()
