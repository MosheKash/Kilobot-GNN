"""bc_offline --distill-from: the teacher is rebuilt from its own checkpoint (any
width, its form flags from meta), and its command replaces the tape's motor
targets everywhere except on arrived decisions and padded steps."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bc_replay import BC_STATES, ARRIVED
from config import Config
from kilobot_gnn import SPLIT_TC_SIZE, build_actor
import bc_offline


def _teacher_ckpt(tmp_path):
    cfg = Config()
    cfg.actor_type = "gru_split_observation"
    cfg.use_arrived_head = True
    cfg.use_turn_anchor = True
    cfg.use_state_head = True
    cfg.use_wall_head = True
    cfg.use_oracle_head = True
    cfg.split_activation = "elu"
    cfg.device = "cpu"
    # a non-default rung: the loader must read the widths off the tensors
    cfg.split_upscale_hidden, cfg.split_gru_hidden, cfg.split_head_hidden = 8, 12, 8
    torch.manual_seed(3)
    actor = build_actor(cfg)
    meta = {k: getattr(cfg, k) for k in ("use_arrived_head", "use_turn_anchor", "use_state_head",
                                         "use_wall_head", "use_oracle_head")}
    meta.update(activation = "elu", oracle_residual = cfg.oracle_residual,
                oracle_residual_turn = cfg.oracle_residual_turn, oracle_head_form = cfg.oracle_head_form)
    path = str(tmp_path / "teacher.pt")
    torch.save({"actor": actor.state_dict(), "meta": meta}, path)
    return actor, path


def _tape(in_features, T = 40, R = 5, seed = 0):
    g = torch.Generator().manual_seed(seed)
    valid = torch.ones(T, R, dtype = torch.bool)
    valid[30:, 0] = False                       # one short sequence (padding)
    state = torch.randint(0, len(BC_STATES), (T, R), generator = g)
    return {"tc": torch.randn(T, R, SPLIT_TC_SIZE, generator = g).half(),
            "prop": torch.randn(T, R, in_features - SPLIT_TC_SIZE, generator = g).half(),
            "tgt": torch.rand(T, R, 2, generator = g).half(),
            "arrived": torch.zeros(T, R).half(),
            "state": state, "valid": valid, "arrived_valid": valid.clone()}


def test_distill_replaces_motor_targets_with_the_teachers(tmp_path):
    actor, path = _teacher_ckpt(tmp_path)
    teacher = bc_offline.load_teacher(path, "cpu")
    assert teacher.hidden_size == 12 and teacher.head1.out_features == 8
    tape = _tape(actor.up1.in_features)
    before = tape["tgt"].clone()
    bc_offline.distill_targets(teacher, tape, "cpu", chunk = 16, batch = 2)

    # the teacher's own roll over the same tape, cold start, one chunk
    actor.eval()
    with torch.no_grad():
        want, *_ = bc_offline.forward_chunk(actor, tape["tc"].float(), tape["prop"].float(),
                                            tape["valid"], actor.initial_hidden(5))
    arrived = tape["state"] == BC_STATES.index(ARRIVED)
    take = tape["valid"] & ~arrived
    assert torch.allclose(tape["tgt"].float()[take], want.half().float()[take], atol = 1e-3)
    keep = ~take
    assert torch.equal(tape["tgt"][keep], before[keep])
    # a student holding the teacher's weights now has ~zero imitation error
    sc = bc_offline.evaluate(actor, tape, "cpu", chunk = 16, batch = 2, dead_stats = False)
    assert sc["balanced"] < 1e-5
