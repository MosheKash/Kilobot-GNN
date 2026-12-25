"""Listen-once (config.peer_once_ticks): a receiver uses one claim per sender. observation.peer_once_ignored."""
import types

import torch

from config import Config
from observation import peer_once_ignored


def _worker(tick, store=None):
    return types.SimpleNamespace(step_count={0: tick}, _peer_once=dict(store or {}))


def _ignored(worker, senders, once, receivers=None):
    n = len(senders)
    receivers = receivers if receivers is not None else [0] * n
    return peer_once_ignored(worker, torch.zeros(n, dtype=torch.long), torch.tensor(receivers), torch.tensor(senders, dtype=torch.float32),
                             types.SimpleNamespace(peer_once_ticks=once)).tolist()


def test_off_by_default_and_never_ignores():
    assert Config().peer_once_ticks == 0 and Config().peer_once_deaf is False
    assert _ignored(_worker(100, {(0, 0, 3): 50}), [3], 0) == [False]


def test_forever_ignores_only_senders_this_receiver_used():
    w = _worker(5000, {(0, 0, 3): 50})
    assert _ignored(w, [3, 4], -1) == [True, False]
    assert _ignored(w, [3], -1, receivers=[1]) == [False]


def test_window_expires():
    store = {(0, 0, 3): 1000}
    assert _ignored(_worker(1399, store), [3], 400) == [True]
    assert _ignored(_worker(1400, store), [3], 400) == [False]


def test_seeds_and_landmarks_are_never_ignored():
    w = _worker(10, {(0, 0, -5): 1, (0, 0, 0): 1, (0, 0, 100000): 1})
    assert _ignored(w, [-5, 0, 100000], -1) == [False, False, False]
