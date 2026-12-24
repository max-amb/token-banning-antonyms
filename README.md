# Token bombing - a research project
This README is human written, I make no such promise about the code.
I wrote a blog post about this [on my website](https://max-amb.com/blog/ppl) where there is an analysis of interesting results.
Results can be found in `./data/` if you want to analyse them yourself and LLM generated pdf reports can be found in `./report/`.

## Goal of the experiment:
The goal of this experiment is to investigate how removing the possibility to have obvious contradictions in LLM generated text effects response quality. We do this by maintaining pairs of words that are contradictions, and varying how we treat them across various configurations.
- Arm A is the control, no effect/modification
- Arm B removes the lower probability token
- Arm C removes both, making it impossible for them to be chosen
- Arm D is described below, `PlaceboBomb`, Has two subarms DB for B and DC likewise

## Design:
- `src/token_bombing/tokenbomb.py` - The `TokenBomb` class
    - `PAIRS = [("true", "false", "verdict"), ("like", "dislike", "sentiment"), ...]` is filled in by the init function reading some file
    - `IDS = [([111, 112], [122]), ...]` when a model is passed the TokenBomb this is filled initially by the tokenizer using `PAIRS`
        - Multiple id's for each word because there are multiple ways to say it, e.g. with capital letters, this is not to be used for word-level reconstruction
        - Ensure matching is done only on pre-spaced words, like " True", so we get words
        - Remove all of these id's in accordance to the arm definition
    - `modify(tensor)` returns a tensor containing the modified tensor after bombing - must be overriden. This should renormalise.
        - It receives a post softmax tensor, the one the model was about to sample from
        - It also modifies internal `TokenBomb` state to save results, this will be where a lot of data will be attained
        - The winner in arm B is the member with the higher max probability across its ids
    - `record(tok)` updates internal state when given the generated token - may be overriden
    - per-step record (append-only), all aggregates are computed from these, never kept as parallel state
        - position
        - trigger pair ids
        - p_winner, p_loser
        - removed ids + masses
        - winner id
        - generated token
        - KL divergence (int||ref)
        - JS divergence (int||ref)

    - Inside individual well named files make subclasses of `TokenBomb` that override `modify`
    - `TokenBomb` must also maintain a store of the probabilities it has removed and the synonyms, indexed by the word: `{"true": [0.05, 0.02, ...], ...}`
    - It should also have state that allows it to determine if we are the probabilities are decaying or just relocating the probability mass
        - This can be done using the dict store of probabilities above, so no extra machinery
    - We should also store trigger rate
    - Also which tokens were outputted instead of the nuked ones?
    - This layer has no interaction with temperatures

    - V1 ONLY:
        - We reject a pair that requires multi-token construction, log why

    - V2 ONLY:
        - It should also have internal state to handle multi-token pairs via word-level reconstruction

- Note that one of the `TokenBomb` objects should be a control, i.e. no bombing!, this is arm A
- We also have arm B and C - the actual tests
- Finally, we need to have arm DB and DC - `PlaceboBomb`s - which just bombs the same amount of the mass as arm B and C respectively
    - The tokens that closest match the probability of the removed one excluding the tokens in PAIRS
    - We copy the probabilities from the B and C runs for bombing

- `src/token_bombing/model.py` - The code that interacts with the model:
    - `class Model`, with interface:
        - `__init__` takes in parameters for model selection, initial prompts, temperature, etc... , as well as a list of `TokenBomb` objects (of length $l$)

    - We run $l$ different rollouts in parallel (not concurrent) on the same starter prompt, and for each wrt its `TokenBomb` object
        - Whenever the model runs, it will set the final state of the model to `token_bomb.modify(final_state)`.
        - Then it will select the next token using sampling - not greedy
        - It will then call `token_bomb.record(tok)` with the generated token

- `src/token_bombing/scoring.py` - The code that runs scoring
    - `class Score`:
        - Gets passed in a `TokenBomb`
        - A "gpt-6.3-astra" (the latest chatgpt) judge that compares the outputs of each of the `TokenBomb` configs passed in and assigns an order
            - Does this by comparing pairwise and then constructing, each pair is measured twice in different orderings
            - Return a weights matrix, this can store the different orderings, so position A-C measures A put first, and C-A measures A second, log even if inconsistent
                - A-C = 1 if A was better than C, for example
                - Maintain a primary matrix with consistent results, and a non primary (secondary) that contains ties
            - It is exceedingly unlikely 6.3 astra prefers GPT-2 through similarity
            - Rubric is SummEval-consistency, maybe more added later, no info given of this experiment
            - verdicts cached by content hash (prompt + texts + judge model + rubric version)
        - Should use api key under `OPENAI_API_KEY`.
        - A different model that isn't used in the eval, e.g. a QWEN, judges perplexity of responses

        - Seperate from the LLM judge, the scoring should also judge distinct-1 and 2, as well as length drift and EOS rate

- `src/token_bombing/control.py` - the controlling script of the program
    - Calls on the model and scoring, and creates the `TokenBomb`'s
    - Opens a file in `data/` that lists all of the prompts that we are to use
    - Iterates through a list of temperatures 
    - Runs `PlaceboBomb` after probabilities from B and C, this should be a per run yoke!

## Prior art (LLM gen)
### 1. Gap claim
No published work keys logit suppression on a contradiction lexicon at decode
time (checked Dec 16, ~16 queries). Nearest neighbors below.
Recheck before writeup: "semantic constraint decoding", GBS/DBA line, 2025-26 venues.

### 2. The phenomenon (why the instrument exists)
- Complement consistency: elicited p + (1-p) sum to 1.18, all 6 models fail (arXiv 2610.32874)
- 17.7% of ChatGPT sentences self-contradictory (ChatProtect, ICLR 24)
- Bayes deviations up to 30%, models bet against own beliefs (arXiv 2511.13240)
- Negation blindness (Kassner & Schütze, ACL 20); poor paraphrase consistency (ParaRel, TACL 21)

### 3. Nearest interventions
- Unlikelihood on inconsistent dialogue: consistency up, no quality collapse (Li et al., ACL 20)
- (G)I-DLE: naive -inf masking distorts + raises variance; KL-preserving doesn't (arXiv 2503.18050)
- TCD: token penalties, model-specific schedules (arXiv 2506.09408)
- CD / DoLa: remove TAIL mass, we remove HEAD mass — the contrast that motivates the quality hypothesis
