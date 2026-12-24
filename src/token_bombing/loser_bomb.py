from .tokenbomb import Removal, TokenBomb


class LoserBomb(TokenBomb):
    arm = "B"

    def modify(self, tensor):
        probabilities = self._lexicon_probs(tensor)
        removed, triggers = [], []
        for _, decision, ids in self._pair_plans(probabilities):
            triggers.append(decision)
            removed.extend(Removal(tok, probabilities[tok], decision.loser_word) for tok in ids)
        matches = self._phrase_matches()
        phrase_removed, decisions = self._phrase_masks(tensor, matches, loser_only=True)
        return self._apply(tensor, probabilities, removed + phrase_removed, triggers,
                           phrase_matches=matches, phrase_decisions=decisions)
