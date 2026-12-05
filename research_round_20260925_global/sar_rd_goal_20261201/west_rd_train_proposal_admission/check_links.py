"""Check disjoint reference-admission reasons and conservative same-role ambiguity."""

import numpy as np
from study import linked


events = np.array([[0., 0.], [100., 0.], [800., 0.], [1600., 0.], [2500., 0.]])
calls = np.array([[50., 0.], [800., 0.], [2501., 0.]])
roles = np.array([1, 1, 1, 1, 2])
admitted = np.ones(len(events), bool)
report, chosen = linked(calls, events, roles, admitted, 200.)
assert report["nonship"] == dict(references=4, none_near=1, ambiguous_only=2, unique=1,
                                 ambiguous_only_with_same_role_row=2)
assert report["ship"]["unique"] == 1 and chosen == {2: 1, 4: 2}
assert linked(calls, events, roles, admitted, 49.)[0]["nonship"]["none_near"] == 3
admitted[1] = False
assert linked(calls, events, roles, admitted, 200.)[0]["nonship"]["ambiguous_only_with_same_role_row"] == 0

