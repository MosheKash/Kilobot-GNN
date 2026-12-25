"""RolloutBuffer: the container one iteration of experience is collected into.

Storage and batching only -- appends per-step graph snapshots and per-decision
records, then yields minibatches. It computes nothing about them; rewards are
reward.py's job and advantages are gae.py's.
"""

import torch
from graph_batch import build_critic_batch
from gae import compute_gae


class DecisionRow:
    """One unpacked GRU decision, served from its worker's packed columns.

    parallel.unpack_buffer used to build a dict of ~9 tensor views per
    decision: measured 5.2 KB of object overhead each against ~0.8 KB of data
    (pp_02), i.e. most of the learner's memory. This reads the same values out
    of the shared columns on access, so `d["prop"]` / `d.get("stop")` behave as
    before, and ppo._stack_decisions gathers whole columns at once.
    """
    __slots__ = ("cols", "row", "step_index", "local")

    def __init__(self, cols, row, step_index, local):
        self.cols, self.row, self.step_index, self.local = cols, row, step_index, local

    def __getitem__(self, key):
        if key == "step_index":
            return self.step_index
        if key == "local":
            return self.local
        if key == "prev_db":
            return None
        return self.cols[key][self.row]

    def get(self, key, default = None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return key in ("step_index", "local", "prev_db") or key in self.cols

    def keys(self):
        return ["step_index", "local", "prev_db"] + list(self.cols)

    def moved(self, step_offset):
        return DecisionRow(self.cols, self.row, self.step_index + step_offset, self.local)


class RolloutBuffer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.steps = []
        self.decisions = []
        self.values = []
        self.advantages = []
        self.returns = []

    def add_step(self, arena_id, env_step, node, edge_index, edge_attr, z,
                 traj_id, reward, term, cut, is_decision, info_reward = None):
        self.steps.append({
            "arena_id": arena_id,
            "env_step": env_step,
            "node": node,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "z": z,
            "traj_id": traj_id,
            "reward": reward,
            "term": term,
            "cut": cut,
            "is_decision": is_decision,
            "info_reward": info_reward
        })
        return len(self.steps) - 1

    def add_decision(self, step_index, local, z, seed, transmission, prev_db, action, old_log_prob, bc_target=None, prev_hidden=None, prop=None, arrived_target=None, was_turning=False, oracle_state=None, stop=None, teacher_motor=None, teacher_stop=None, teacher_driven=None):
        self.decisions.append({
            "step_index": step_index,
            "local": local,
            "z": z,
            "seed": seed,
            "transmission": transmission,
            "prev_db": prev_db,
            "action": action,
            "old_log_prob": old_log_prob,
            "bc_target": bc_target,
            "prev_hidden": prev_hidden,
            "prop": prop,
            "arrived_target": arrived_target,
            "was_turning": was_turning,
            "oracle_state": oracle_state,
            "stop": stop,   # config.stop_sampled's hold sample (1/0); None when off
            # config.teacher_ckpt's labels (teacher.py): the teacher's motor
            # pre-activation (2) and arrival decision (1/0); None when off
            "teacher_motor": teacher_motor,
            "teacher_stop": teacher_stop,
            # config.teacher_drive_p0: 1 when the teacher drove this decision
            # (PPO's surrogate skips it); None when teacher-driven collection is off
            "teacher_driven": teacher_driven
        })

    def _old_values(self, critic):
        device = next(critic.parameters()).device
        chunk = getattr(self.cfg, "critic_chunk_steps", 0)
        n = len(self.steps)
        if not chunk or chunk <= 0:
            chunk = n if n > 0 else 1
        flats = []
        with torch.no_grad():
            for i in range(0, n, chunk):
                sl = self.steps[i:i + chunk]
                nodes = [s["node"] for s in sl]
                edge_indices = [s["edge_index"] for s in sl]
                edge_attrs = [s["edge_attr"] for s in sl]
                zs = [s["z"] for s in sl]
                x, edge_attr, edge_index, z, batch = build_critic_batch(nodes, edge_indices, edge_attrs, zs)
                f = critic(x.to(device), edge_attr.to(device), edge_index.to(device), z.to(device), batch.to(device)).squeeze(-1).cpu()
                flats.append(f)
        flat = torch.cat(flats) if flats else torch.zeros(0)

        values = []
        offset = 0
        for s in self.steps:
            m = s["node"].shape[0]
            values.append(flat[offset:offset + m])
            offset += m
        return values

    def critic_chunks(self, chunk_size):
        # Yield batched critic inputs and matching targets, chunk_size steps at a
        # time, so the critic forward and backward stay within GPU memory.
        # Requires self.returns to be populated (call compute_returns first).
        n = len(self.steps)
        if not chunk_size or chunk_size <= 0:
            chunk_size = n if n > 0 else 1
        for i in range(0, n, chunk_size):
            sl = self.steps[i:i + chunk_size]
            nodes = [s["node"] for s in sl]
            edge_indices = [s["edge_index"] for s in sl]
            edge_attrs = [s["edge_attr"] for s in sl]
            zs = [s["z"] for s in sl]
            x, edge_attr, edge_index, z, batch = build_critic_batch(nodes, edge_indices, edge_attrs, zs)
            targets = torch.cat(self.returns[i:i + chunk_size], dim=0)
            yield x, edge_attr, edge_index, z, batch, targets

    def compute_returns(self, critic):
        cfg = self.cfg
        self.values = self._old_values(critic)
        self.advantages = [torch.zeros_like(v) for v in self.values]
        self.returns = [torch.zeros_like(v) for v in self.values]

        groups = {}
        for si in range(len(self.steps)):
            traj = self.steps[si]["traj_id"]
            for local in range(traj.shape[0]):
                key = int(traj[local])
                groups.setdefault(key, []).append((self.steps[si]["env_step"], si, local))

        for key in groups:
            items = sorted(groups[key])
            rewards = torch.stack([self.steps[si]["reward"][local] for _, si, local in items])
            values = torch.stack([self.values[si][local] for _, si, local in items])
            term = torch.stack([self.steps[si]["term"][local] for _, si, local in items])
            cut = torch.stack([self.steps[si]["cut"][local] for _, si, local in items])
            boot = values

            adv, ret = compute_gae(rewards, values, term, cut, boot, cfg.gamma, cfg.gae_lambda)

            for idx in range(len(items)):
                _, si, local = items[idx]
                self.advantages[si][local] = adv[idx]
                self.returns[si][local] = ret[idx]

    def decision_message_returns(self, return_terms = False):
        """Per decision: the information credit its MESSAGE earned
        (docs/research/credit_assignment_design.md 3b) -- the sum of the robot's
        info_reward over the ticks after the decision up to and including its
        next decision, i.e. while that decision's broadcast was on air (a
        transmission reaches receivers the tick after it is set and stays until
        the next decision replaces it). Immediate credit: no gamma, no GAE.
        Zeros when no step carries an info_reward. return_terms: also the
        per-decision list of the per-tick values summed (for offline clip
        studies)."""
        out = torch.zeros(len(self.decisions))
        terms = [[] for _ in self.decisions]
        if not any(s.get("info_reward") is not None for s in self.steps):
            return (out, terms) if return_terms else out
        dec_at = {(d["step_index"], d["local"]): i for i, d in enumerate(self.decisions)}
        groups = {}
        for si in range(len(self.steps)):
            traj = self.steps[si]["traj_id"]
            for local in range(traj.shape[0]):
                groups.setdefault(int(traj[local]), []).append((self.steps[si]["env_step"], si, local))
        for key in groups:
            on_air = None
            for _, si, local in sorted(groups[key]):
                info = self.steps[si].get("info_reward")
                if on_air is not None and info is not None:
                    v = float(info[local])
                    out[on_air] += v
                    if return_terms and v != 0.0:
                        terms[on_air].append(v)
                d = dec_at.get((si, local))
                if d is not None:
                    on_air = d
        return (out, terms) if return_terms else out

    def decision_advantages(self):
        out = []
        for d in self.decisions:
            out.append(self.advantages[d["step_index"]][d["local"]])
        return torch.stack(out) if out else torch.zeros(0)
