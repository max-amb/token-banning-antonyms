from bisect import bisect_left

import torch

from .tokenbomb import Removal, TokenBomb


class PlaceboBomb(TokenBomb):
    def __init__(self, lexicon, source, *, vocab_size):
        super().__init__(lexicon)
        if source.lexicon != lexicon or source.arm not in ("B", "C") or not source.steps:
            raise ValueError("placebo requires a completed B or C rollout with the same lexicon")
        self.arm = "D" + source.arm
        self._source_steps = source.steps
        self._eligible = torch.tensor(
            [i for i in range(vocab_size) if i not in lexicon.excluded_ids], dtype=torch.long,
        )

    def modify(self, tensor):
        source = self._source_steps[self.position] if self.position < len(self._source_steps) else None
        probabilities = self._lexicon_probs(tensor)
        targets = source.removed if source else ()
        removed = []
        eligible_mass = None
        if targets:
            eligible = self._eligible.to(tensor.device)
            actual = tensor[eligible]
            eligible_mass = actual.sum().item()
            order = actual.argsort(stable=True)
            masses = actual[order].tolist()
            ids = eligible[order].tolist()
            for target in sorted(targets, key=lambda item: (-item.mass, item.token_id)):
                if not masses:
                    break  # Missing matches remain visible in yoke_targets.
                i = bisect_left(masses, target.mass)
                # Choose the closest unused probability; ties use the lower
                # probability, then the lower token ID at that probability.
                if i == len(masses) or (
                    i > 0 and target.mass - masses[i - 1] <= masses[i] - target.mass
                ):
                    i = bisect_left(masses, masses[i - 1], 0, i)
                removed.append(Removal(ids.pop(i), masses.pop(i), None))
        return self._apply(tensor, probabilities, removed, source.triggers if source else (),
                           yoke_source=self.arm[1], yoke_targets=targets, yoke_eligible_mass=eligible_mass)
