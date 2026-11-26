from __future__ import annotations

from dataclasses import asdict, dataclass, field
import torch
from mjgpt_training.tokenizer import TokenizedSample
from .grp import RANK_REWARDS, round_feature


@dataclass
class Decision:
    input_ids: list[int]
    choice_position: int
    action_positions: list[int]
    action: int
    old_log_probs: list[float]
    reference_log_probs: list[float]
    old_value: float
    event_index: int
    decision_id: int
    candidates: list[str]
    decision_type: str
    applied: bool = False
    reward: float = 0.
    terminated: bool = False
    advantage: float = 0.
    target: float = 0.

    @property
    def autonomous(self):
        return len(self.action_positions) > 1

    def sample(self):
        return TokenizedSample(self.input_ids, self.choice_position, self.action_positions,
                               self.action, self.decision_type)


@dataclass
class Episode:
    game_id: str
    seed: int
    seat: int
    policy_version: int
    opponent: str
    decisions: list[Decision]
    rank: int
    score: int
    reward_details: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**{**value, 'decisions': [Decision(**d) for d in value['decisions']]})


def assign_rewards(episode, events, grp=None):
    records = episode.decisions
    if not records:
        return
    for record in records:
        record.reward = 0.
        record.terminated = False
    terminal_reward = RANK_REWARDS[episode.rank - 1]
    if grp is None:
        records[-1].reward = terminal_reward
    else:
        starts = [(i, e) for i, e in enumerate(events) if e['type'] == 'start_kyoku']
        rewards, probabilities, values = grp.rewards([round_feature(e) for _, e in starts],
                                                    episode.seat, episode.rank)
        # Reward boundaries belong to the transition after the last preceding decision.
        # Before the first learner action, retain accumulated rewards on its first transition.
        boundaries = [i for i, _ in starts[1:]] + [len(events)]
        cursor = 0
        for boundary, reward in zip(boundaries, rewards):
            while cursor + 1 < len(records) and records[cursor + 1].event_index < boundary:
                cursor += 1
            records[cursor].reward += reward
        episode.reward_details = dict(probabilities=probabilities, values=values,
                                      round_rewards=rewards, terminal_reward=terminal_reward)
    records[-1].terminated = True


def compute_returns(episodes, gamma=1., gae_lambda=.95):
    records = []
    for episode in episodes:
        if episode.decisions and not episode.decisions[-1].terminated:
            raise ValueError('incomplete episode cannot enter PPO')
        advantage = 0.
        next_value = 0.
        for record in reversed(episode.decisions):
            continuation = 0. if record.terminated else 1.
            delta = record.reward + gamma * continuation * next_value - record.old_value
            advantage = delta + gamma * gae_lambda * continuation * advantage
            record.advantage = advantage
            record.target = advantage + record.old_value
            next_value = record.old_value
        records.extend(episode.decisions)
    active = [r for r in records if r.autonomous]
    if active:
        advantages = torch.tensor([r.advantage for r in active], dtype=torch.float64)
        scale = advantages.std(unbiased=False).item()
        mean = advantages.mean().item()
        for record in active:
            record.advantage = (record.advantage - mean) / scale if scale > 0 else 0.
    return records
