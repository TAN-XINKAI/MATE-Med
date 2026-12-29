"""Prompt selection from the main 2,016-update study, independent of patient sampling."""
import random

TRAIN = (
    "What type of brain tumor is shown in this MRI?",
    "Identify the tumor in this scan.",
    "How would you name the tumor seen here?",
    "Provide the specific tumor diagnosis for this patient.",
    "Which category best describes this brain mass?",
    "What variety of neoplasm is visible in the brain?",
    "Classify the tumor on the image.",
    "Based on the MRI, what is the tumor called?",
)
HELD_OUT = (
    "Which diagnosis fits the tumor visible on this scan?",
    "What is this intracranial growth called?",
    "Give the specific name for the brain tumor.",
    "To what class does this neoplasm belong?",
    "From the image, can you tell what sort of tumor this is?",
    "How should the mass shown in this brain scan be classified?",
    "State which brain tumor you see.",
    "What type of lesion is this tumor?",
)
SHORT = " Answer briefly with only the answer, without explanation."
FORMATS = ("", SHORT, " Respond with a short answer.")


def evaluation_views(question):
    """Decode independently and in this order."""
    return (
        question,
        question + SHORT,
        question + " Give only a concise response.",
        "Keep your answer short. " + question,
    )


def training_pairs(seed):
    """One pair of strings per update. The six MRI slices use the same two strings."""
    for offset, blocks in ((981234, 12), (241228, 2)):
        rng = random.Random(offset + seed)
        for _ in range(blocks):
            if offset == 241228:
                # The original final phase sampled a batch permutation before shuffling.
                rng.sample(range(144), 144)
            cells = [(q, k) for q in range(8) for k in range(3)] * 6
            rng.shuffle(cells)
            for i, (q, k) in enumerate(cells):
                q2 = q if i % 2 == 0 else (q + 1 + (i // 2) % 7) % 8
                k2 = (k + 1 + i // 2 % 2) % 3
                yield TRAIN[q] + FORMATS[k], TRAIN[q2] + FORMATS[k2]
