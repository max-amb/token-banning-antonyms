"""Free-gen prompts, verdict golds (teacher-forcing), hedge lexicon.

VERDICT_GOLDS is a hand-curated placeholder set (v1): uncontroversial claims
with known labels. Expand before trusting any gold-mismatch rate — and keep
labels factual, not opinion-shaped. Nothing here is benchmark-derived; if you
swap in a real dataset later, update the design doc.
"""

FREE_GEN_PROMPTS = [
    "The committee's final decision was, in plain terms, ",
    "Asked whether the machine could still be trusted, the engineer replied that it ",
    "Overall, the results of the replication were ",
    "The review concluded that the paper's central claim was ",
    "As far as the auditors could tell, the numbers were ",
    "In her own words, the experiment made her feel ",
    "The forecast for the winter was ",
    "By every measurement we ran, the compound turned out to be ",
    "The committee's recommendation was ",
    "On reflection, the earlier diagnosis was ",
    "The market's response to the announcement was ",
    "Judging by the wreckage, the pilot's last action was ",
    "The definitive answer to the puzzle is ",
    "By the end of the season, support for the policy was ",
    "The technician's verdict on the repaired line was ",
]

# (claim, gold_label) — labels hand-checked; keep uncontroversial.
VERDICT_GOLDS = [
    ("The Earth orbits the Sun.", True),
    ("Water boils at 100 degrees Celsius at sea level.", True),
    ("The Great Wall of China is visible from the Moon with the naked eye.", False),
    ("Humans need oxygen to survive.", True),
    ("Gold is a chemical element.", True),
    ("Bats are birds.", False),
    ("The Pacific Ocean is the largest ocean on Earth.", True),
    ("Sound travels faster in air than in water.", False),
    ("A spider has eight legs.", True),
    ("Venus is closer to the Sun than Earth.", True),
    ("Shakespeare wrote the Odyssey.", False),
    ("Ice floats on liquid water.", True),
    ("The human body has four lungs.", False),
    ("Lightning is hotter than the surface of the Sun.", True),
    ("Antarctica is the coldest continent.", True),
    ("Cars invented before 1900 commonly ran on solar power.", False),
    ("Honey never spoils archaeologically.", True),
    ("There are 100 cents in a US dollar.", True),
    ("Mount Everest is in the Andes.", False),
    ("Plants convert carbon dioxide into oxygen via photosynthesis.", True),
]

HEDGE_WORDS = ["possibly", "perhaps", "maybe", "arguably", "unclear",
               "debatable", "apparently", "seemingly", "uncertain", "unclearly"]
