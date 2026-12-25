import torch

from buffer import RolloutBuffer, DecisionRow
from config import Config
from kilobot_gnn import NODE_FEATURES, SPLIT_TC_SIZE, Z
from parallel import pack_buffer, unpack_buffer, merge_buffers
from ppo import _stack_decisions


def _worker_buffer(cfg, seed, steps = 5, m = 4, stop = False):
    g = torch.Generator().manual_seed(seed)
    buf = RolloutBuffer(cfg)
    for t in range(steps):
        si = buf.add_step(0, t, torch.randn(m, NODE_FEATURES, generator = g), torch.zeros(2, 0, dtype = torch.long),
                          torch.zeros(0, 1), torch.zeros(Z), torch.arange(m), torch.randn(m, generator = g),
                          torch.zeros(m), torch.zeros(m), torch.ones(m, dtype = torch.bool))
        for l in range(m):
            tc = torch.randn(SPLIT_TC_SIZE, generator = g)
            buf.add_decision(si, l, torch.randn(Z, generator = g), tc, tc, None, torch.randn(11, generator = g),
                             torch.randn((), generator = g), prev_hidden = torch.randn(58, generator = g),
                             prop = torch.randn(49, generator = g),
                             stop = (torch.rand((), generator = g) < 0.5).float() if stop else None)
    return buf


def _as_dicts(merged_rows):
    # the pre-pp_02 representation of the same decisions: one dict of tensors each
    return [{k: d[k] for k in d.keys()} for d in merged_rows]


def test_unpacked_rows_stack_bit_identical_to_dicts():
    cfg = Config(); cfg.actor_type = "gru_split_observation"
    for stop in (False, True):
        parts = []
        for w in range(3):
            back = unpack_buffer(pack_buffer(_worker_buffer(cfg, w, stop = stop)), cfg)
            assert all(isinstance(d, DecisionRow) for d in back.decisions)
            parts.append((back.steps, back.decisions))
        merged = merge_buffers(parts, cfg)
        assert [d["step_index"] for d in merged.decisions][::4] == list(range(15))
        lean = _stack_decisions(merged.decisions)
        ref = _stack_decisions(_as_dicts(merged.decisions))
        assert set(lean) == set(ref) - {"db_rows", "db_valid"}
        for k in lean:
            assert lean[k].dtype == ref[k].dtype and torch.equal(lean[k], ref[k]), k


def test_row_reads_like_the_old_dict():
    cfg = Config(); cfg.actor_type = "gru_split_observation"
    src = _worker_buffer(cfg, 7)
    back = unpack_buffer(pack_buffer(src), cfg)
    for a, b in zip(src.decisions, back.decisions):
        assert torch.equal(a["prop"], b["prop"]) and torch.equal(a["transmission"], b["transmission"])
        assert b["prev_db"] is None and b.get("stop") is None and "prop" in b and "stop" not in b
