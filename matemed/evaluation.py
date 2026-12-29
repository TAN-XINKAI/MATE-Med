"""Cheng full-response normalization and four-view scoring."""
import re

NAMES = ("Meningioma", "Glioma", "Pituitary tumor")


def normalize(text):
    return " ".join(re.sub("[^a-z0-9]+", " ", text.lower()).split())


def score_group(label, replies):
    """Require the four strings in evaluation_views order. Unknown responses count as errors."""
    names = [normalize(name) for name in NAMES]
    if len(replies) != 4 or normalize(label) not in names:
        raise ValueError("Expected a known label and four independent replies")
    predicted = [normalize(reply) for reply in replies]
    correct = [p == normalize(label) for p in predicted]
    recognized = set(predicted).intersection(names)
    return {
        "individual": sum(correct)/4,
        "strict": int(all(correct)),
        "unseen": sum(correct[2:])/2,
        "both": int(all(correct[2:])),
        "switch": int(len(recognized) >= 2),
        "same_wrong": int(bool(recognized) and len(set(predicted)) == 1 and not any(correct)),
        "invalid": sum(p not in names for p in predicted)/4,
    }
