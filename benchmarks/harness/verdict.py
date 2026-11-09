"""The A/B verdict, in a module of its own so the dashboard can use it without NumPy."""


def verdict(base: dict, head: dict) -> str:
    """
    Say whether the timings separate: ``'head faster'`` / ``'head slower'`` only if the ranges
    [min, max] of the two trees do not overlap, else ``'indistinguishable'``.
    """
    if max(head['times_s']) < min(base['times_s']):
        return 'head faster'
    if min(head['times_s']) > max(base['times_s']):
        return 'head slower'
    return 'indistinguishable'
