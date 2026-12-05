"""Select a bounded report prefix while preserving unmeasured inherited reports."""

import numpy as np


def select(inherited, reranked, supported, *, cutoff, percent):
    if not (len(inherited) == len(reranked) == len(supported) and 0 <= percent <= 100):
        raise ValueError("Expected aligned candidates and a percentage from 0 to 100")
    inherited_pass = inherited >= cutoff
    fallback = np.flatnonzero(inherited_pass & ~supported)
    supported_rows = np.flatnonzero(supported)
    report_count = int(inherited_pass.sum())
    requested_cap = report_count * percent // 100
    quota = max(0, requested_cap - len(fallback))
    priority = np.lexsort((supported_rows, -inherited[supported_rows], -reranked[supported_rows]))
    chosen = np.sort(np.concatenate((fallback, supported_rows[priority[:quota]])))
    return chosen, dict(inherited_reports=report_count, requested_cap=requested_cap,
                        fallback_reports=len(fallback), realized_reports=len(chosen),
                        floor_excess=max(0, len(fallback) - requested_cap))
