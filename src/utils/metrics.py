"""
Online error metrics for the continual corruption stream.

"Online" means each batch is scored with the predictions the method made when
the batch arrived (before any adaptation step on that batch), as in TENT,
CoTTA and SAR. Labels are used only here, for measurement, never to adapt.
"""


class ErrorMeter:
    """Accumulates the number of wrong predictions per corruption."""

    def __init__(self):
        self.wrong, self.total = {}, {}

    def update(self, corruption, logits, y):
        wrong = (logits.argmax(1) != y).sum().item()
        self.wrong[corruption] = self.wrong.get(corruption, 0) + wrong
        self.total[corruption] = self.total.get(corruption, 0) + len(y)

    def errors(self):
        """Error in % per corruption, in the order the corruptions arrived."""
        return {c: 100 * self.wrong[c] / self.total[c] for c in self.wrong}

    def mean_error(self):
        """Mean of the per-corruption errors (the number reported in papers)."""
        errors = self.errors()
        return sum(errors.values()) / len(errors)
