"""Fixed-amplitude comparisons chosen on the early calibration domain."""

from functools import partial


FACTORS = {"baseline": 0., "times_one_sixteenth": .0625, "times_one_eighth": .125,
           "times_one_quarter": .25, "times_one_half": .5, "union_physical": 1.}


def scale(raw, _margin, supports, *, factor):
    return raw * factor, dict(factor=factor, scored=int(supports["union"].sum()))


FIXED_READOUTS = {name: partial(scale, factor=factor) for name, factor in FACTORS.items()
                  if 0. < factor < 1.}


def choose_early(calibrated):
    def best(target):
        eligible = [(arm, entry["ensemble"][target]) for arm, entry in calibrated.items() if arm in FACTORS]
        options = []
        for arm, point in eligible:
            if point is None or point["tp"] <= 0:
                continue
            n = point["tp"]
            extra = point["fp"]
            if target == "high":
                if point["recall"] < .8:
                    continue
                key = (extra, -n, FACTORS[arm])
            else:
                if point["precision"] < .9 or point["extra_per_1000_km2"] > 1.:
                    continue
                key = (-n, extra, FACTORS[arm])
            options.append((key, arm, point))
        if not options:
            return None
        _, arm, point = min(options, key=lambda option: option[0])
        return dict(arm=arm, factor=FACTORS[arm], calibration=point)

    return {target: best(target) for target in ("high", "joint")}

