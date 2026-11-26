def exact_reward(completions, answer, **kwargs):
    return [float(text.strip() == expected.strip()) for text, expected in zip(completions, answer, strict=True)]


def smoke_length_reward(completions, **kwargs):
    """Explicit synthetic-test reward, selected only by the smoke configuration."""
    return [-len(text.strip()) / 100 for text in completions]
