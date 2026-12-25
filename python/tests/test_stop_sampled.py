import torch

from kilobot_gnn import SplitObservationActor, Critic, NODE_FEATURES, SPLIT_TC_SIZE, SPLIT_SEED_OFFSET, SPLIT_ODOM_SIZE, Z
from policy import GaussianPolicy
from buffer import RolloutBuffer
from config import Config
from parallel import pack_buffer, unpack_buffer
from ppo import ppo_update, _stack_decisions


# config.stop_sampled: the hold sample's Bernoulli log-prob joins the PPO
# log-prob, so PPO trains head_arrived (nothing else does in RL).

def _cfg():
    cfg = Config()
    cfg.actor_type = "gru_split_observation"
    cfg.minibatch = 32
    cfg.ppo_epochs = 4
    cfg.entropy_coef = 0.0
    cfg.stop_sampled = True
    return cfg


def _batch(cfg, n):
    is_seed = torch.rand(n) > 0.5
    tc = torch.zeros(n, SPLIT_TC_SIZE)
    tc[is_seed, SPLIT_SEED_OFFSET + 1] = 1.0
    tc[~is_seed, 0] = 1.0
    prop = 0.05 * torch.randn(n, SPLIT_ODOM_SIZE)
    return is_seed, tc, prop, torch.zeros(n, cfg.split_gru_hidden)


def _collect(policy, cfg, it, n = 64, stop = True):
    is_seed, tc, prop, h0 = _batch(cfg, n)
    with torch.no_grad():
        u, _env, lp, _h = policy.act_batch_split(tc, prop, h0, deterministic = False)
        logit = policy.actor._arrived_logit.squeeze(-1)
        hold = (torch.rand(n) < torch.sigmoid(logit)).float()
        lp = lp + torch.where(hold > 0.5, torch.nn.functional.logsigmoid(logit),
                              torch.nn.functional.logsigmoid(-logit))
    # hold exactly on seed events
    reward = (hold == is_seed.float()).float()
    buf = RolloutBuffer(cfg)
    node = torch.zeros(n, NODE_FEATURES)
    si = buf.add_step(0, it, node, torch.zeros(2, 0, dtype = torch.long), torch.zeros(0, 1), torch.zeros(Z),
                      torch.arange(n), reward, torch.ones(n), torch.ones(n), torch.ones(n, dtype = torch.bool))
    for i in range(n):
        buf.add_decision(si, i, torch.zeros(Z), tc[i], tc[i], None, u[i], lp[i], prev_hidden = h0[i],
                         prop = prop[i], stop = hold[i] if stop else None)
    return buf, is_seed, tc, prop, h0


def test_stop_sampled_trains_arrived_head():
    torch.manual_seed(0)
    cfg = _cfg()
    policy = GaussianPolicy(SplitObservationActor(gru_hidden = cfg.split_gru_hidden, use_arrived_head = True),
                            cfg.log_std_init)
    critic = Critic()
    aopt = torch.optim.Adam(policy.parameters(), lr = 1e-3)
    copt = torch.optim.Adam(critic.parameters(), lr = cfg.critic_lr)
    for it in range(40):
        buf, *_ = _collect(policy, cfg, it)
        ppo_update(policy, critic, aopt, copt, buf, cfg)
    _b, is_seed, tc, prop, h0 = _collect(policy, cfg, 99, n = 256)
    with torch.no_grad():
        policy.act_batch_split(tc, prop, h0, deterministic = True)
        p = torch.sigmoid(policy.actor._arrived_logit.squeeze(-1))
    assert float(p[is_seed].mean()) > 0.8
    assert float(p[~is_seed].mean()) < 0.2


def test_stop_field_round_trips_and_is_absent_when_off():
    torch.manual_seed(1)
    cfg = _cfg()
    policy = GaussianPolicy(SplitObservationActor(gru_hidden = cfg.split_gru_hidden, use_arrived_head = True),
                            cfg.log_std_init)
    buf, *_ = _collect(policy, cfg, 0, n = 8)
    back = unpack_buffer(pack_buffer(buf), cfg)
    assert torch.equal(_stack_decisions(back.decisions)["stop"], _stack_decisions(buf.decisions)["stop"])
    off, *_ = _collect(policy, cfg, 0, n = 8, stop = False)
    assert "stop" not in _stack_decisions(off.decisions)
    assert "stop" not in pack_buffer(off)["decisions"]
