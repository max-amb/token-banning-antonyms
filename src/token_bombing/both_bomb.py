from .tokenbomb import Removal, TokenBomb


class BothBomb(TokenBomb):
    arm = "C"

    def modify(self, tensor):
        probabilities = self._lexicon_probs(tensor)
        removed, triggers = [], []
        for pair, decision, _ in self._pair_plans(probabilities):
            triggers.append(decision)
            for word, ids in ((pair.pair.left, pair.left), (pair.pair.right, pair.right)):
                removed.extend(Removal(tok, probabilities[tok], word) for tok in ids)
        matches = self._phrase_matches()
        phrase_removed, decisions = self._phrase_masks(tensor, matches, loser_only=False)
        return self._apply(tensor, probabilities, removed + phrase_removed, triggers,
                           phrase_matches=matches, phrase_decisions=decisions)
