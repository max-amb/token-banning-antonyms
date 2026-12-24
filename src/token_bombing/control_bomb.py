from .tokenbomb import TokenBomb


class ControlBomb(TokenBomb):
    arm = "A"

    def modify(self, tensor):
        return self._apply(tensor, self._lexicon_probs(tensor))
