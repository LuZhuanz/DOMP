from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
import torch
from mjgpt_training.model import MahjongPolicyModel, ModelConfig
from mjgpt_training.tokenizer import MahjongVocab
from .model import CriticConfig, MahjongActorCritic


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def load_policy(directory, step=None, *, device='cpu'):
    directory = Path(directory)
    prefix = directory / 'checkpoints' / f'step_{step}_' if step is not None else None
    def path(name):
        return Path(str(prefix) + name) if prefix else directory / name
    config = ModelConfig(**json.loads(path('model_config.json').read_text()))
    vocab = MahjongVocab.load(directory / 'vocab.json')
    policy = MahjongPolicyModel(config)
    policy.load_state_dict(torch.load(path('model.pt'), map_location='cpu', weights_only=True))
    return policy.to(device).eval(), vocab


def load_actor(directory, *, device='cpu'):
    directory = Path(directory)
    policy, vocab = load_policy(directory)
    critic_path = directory / 'critic_config.json'
    critic = CriticConfig(**json.loads(critic_path.read_text())) if critic_path.exists() else None
    model = MahjongActorCritic(policy, critic).to(device).eval()
    if (directory / 'value_head.pt').exists():
        model.value_head.load_state_dict(torch.load(directory / 'value_head.pt', map_location='cpu', weights_only=True))
    return model, vocab


def load_sft(directory, step=None, *, device='cpu', critic=None, precision='fp32'):
    policy, vocab = load_policy(directory, step)
    return MahjongActorCritic(policy, critic, precision).to(device).eval(), vocab


def save_checkpoint(root, model, vocab, optimizer, state, config, generator, *, best=False):
    root = Path(root)
    name = f"round_{state['completed_rounds']:04d}_rollout_{state.get('rollout_id', 0):04d}"
    parent = root / 'checkpoints'
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / name
    if target.exists():
        raise FileExistsError(target)
    pending = parent / (name + '.pending')
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir()
    torch.save(model.policy.state_dict(), pending / 'model.pt')
    torch.save(model.value_head.state_dict(), pending / 'value_head.pt')
    torch.save(optimizer.state_dict(), pending / 'optimizer.pt')
    torch.save(dict(python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    update_rng=generator.get_state()), pending / 'runtime.pt')
    write_json(pending / 'model_config.json', asdict(model.policy.config))
    write_json(pending / 'critic_config.json', asdict(model.critic_config))
    vocab.save(pending / 'vocab.json')
    write_json(pending / 'rl_config.json', config)
    write_json(pending / 'rl_state.json', state)
    # Directory rename commits the complete generation before a single pointer transaction.
    pending.rename(target)
    pointers = json.loads((root / 'pointers.json').read_text()) if (root / 'pointers.json').exists() else {}
    pointers['latest'] = str(target.relative_to(root))
    if best:
        pointers['best'] = pointers['latest']
    write_json(root / 'pointers.json', pointers)
    return target


def resolve_checkpoint(root, kind='latest'):
    root = Path(root)
    target = root / json.loads((root / 'pointers.json').read_text())[kind]
    if not (target / 'rl_state.json').is_file() or target.name.endswith('.pending'):
        raise FileNotFoundError('checkpoint generation was not committed')
    return target


def restore_checkpoint(root, model, optimizer, generator):
    target = resolve_checkpoint(root)
    model.policy.load_state_dict(torch.load(target / 'model.pt', map_location='cpu', weights_only=True))
    model.value_head.load_state_dict(torch.load(target / 'value_head.pt', map_location='cpu', weights_only=True))
    optimizer.load_state_dict(torch.load(target / 'optimizer.pt', map_location=next(model.parameters()).device,
                                         weights_only=True))
    runtime = torch.load(target / 'runtime.pt', map_location='cpu', weights_only=True)
    random.setstate(runtime['python_rng'])
    torch.set_rng_state(runtime['torch_rng'])
    if runtime['cuda_rng'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(runtime['cuda_rng'])
    generator.set_state(runtime['update_rng'])
    return json.loads((target / 'rl_state.json').read_text())


def retain_checkpoints(root):
    root = Path(root)
    pointers = json.loads((root / 'pointers.json').read_text())
    retained = {str((root / p).resolve()) for p in pointers.values()}
    for directory in (root / 'checkpoints').glob('round_*'):
        if directory.is_dir() and str(directory.resolve()) not in retained:
            shutil.rmtree(directory)
