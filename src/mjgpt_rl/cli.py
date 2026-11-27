from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description='Local GRP and PPO tools; no automatic training.')
    sub = parser.add_subparsers(dest='command', required=True)
    data = sub.add_parser('prepare-grp', help='extract and split full games; no optimizer updates')
    data.add_argument('--manifest', '--dataset', type=Path, default=Path('dataset'))
    data.add_argument('--sample-games', type=int, default=50000)
    data.add_argument('--workers', type=int, default=4)
    data.add_argument('--exclude', type=Path)
    data.add_argument('--output-dir', type=Path, required=True)
    data.add_argument('--validation-fraction', type=float, default=.1)
    data.add_argument('--seed', type=int, default=43)
    grp = sub.add_parser('train-grp', help='explicitly train an independent GRP')
    grp.add_argument('--data-dir', type=Path, required=True)
    grp.add_argument('--output-dir', type=Path, required=True)
    grp.add_argument('--epochs', type=int, default=5)
    grp.add_argument('--batch-size', type=int, default=128)
    grp.add_argument('--lr', type=float, default=.001)
    grp.add_argument('--seed', type=int, default=43)
    grp.add_argument('--device', default='cpu')
    prepare = sub.add_parser('prepare', help='model/engine checks without training')
    prepare.add_argument('--config', type=Path)
    prepare.add_argument('--sft-run', type=Path)
    prepare.add_argument('--sft-step', type=int)
    prepare.add_argument('--grp-checkpoint', type=Path)
    prepare.add_argument('--reward-mode', choices=['grp', 'terminal'], default='grp')
    prepare.add_argument('--output-dir', type=Path)
    prepare.add_argument('--device', default='cpu')
    prepare.add_argument('--probe-games', type=int, default=0,
                         help='optional full hanchan probe, minimum four seat rotations')
    train = sub.add_parser('train', help='explicit PPO start after successful prepare')
    train.add_argument('--config', type=Path, required=True)
    train.add_argument('--resume', action='store_true')
    evaluation = sub.add_parser('eval', help='fixed-opponent argmax evaluation')
    evaluation.add_argument('--checkpoint', type=Path, required=True)
    evaluation.add_argument('--config', type=Path, required=True)
    evaluation.add_argument('--seeds', type=Path, help='JSON seed list (defaults to the configured split)')
    evaluation.add_argument('--output-dir', type=Path, required=True)
    evaluation.add_argument('--confirmation', action='store_true', help='one-time held-out comparison')
    args = parser.parse_args(argv)
    if args.command == 'prepare-grp':
        from .grp_data import prepare_data
        result = prepare_data(args.manifest, args.output_dir, exclude=args.exclude,
                              validation_fraction=args.validation_fraction, seed=args.seed,
                              sample_games=args.sample_games, workers=args.workers)
    elif args.command == 'train-grp':
        from .grp_data import train_grp
        result = str(train_grp(args.data_dir, args.output_dir, epochs=args.epochs,
                              batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=args.device))
    else:
        from .train import RLConfig
        if args.command == 'prepare' and args.config is None:
            if args.sft_run is None or args.output_dir is None:
                parser.error('prepare requires --config or --sft-run and --output-dir')
            config = RLConfig.from_dict(dict(sft_run=str(args.sft_run.resolve()),
                       sft_step=args.sft_step, output_dir=str(args.output_dir.resolve()),
                       reward_mode=args.reward_mode, device=args.device,
                       grp_checkpoint=str(args.grp_checkpoint.resolve()) if args.grp_checkpoint else None,
                       gae_lambda=1. if args.reward_mode == 'terminal' else .95))
        else:
            config = RLConfig.from_dict(json.loads(args.config.read_text()))
        if args.command == 'prepare':
            from .train import prepare
            result = prepare(config, probe_games=args.probe_games)
        elif args.command == 'train':
            from .train import train
            result = str(train(config, resume=args.resume))
        else:
            from .checkpoint import load_policy, write_json
            from .model import resolve_precision
            from .evaluate import evaluate_checkpoint, paired_bootstrap
            start, count = ((config.confirmation_seed_start, config.confirmation_seed_count) if args.confirmation
                            else (config.development_seed_start, config.development_seed_count))
            seeds = json.loads(args.seeds.read_text()) if args.seeds else list(range(start, start + count))
            if not seeds or len(set(seeds)) != len(seeds):
                raise ValueError('seeds must be a nonempty distinct list')
            held_out = range(config.confirmation_seed_start, config.confirmation_seed_start + config.confirmation_seed_count)
            if config.collection.env_workers and not args.confirmation and any(seed in held_out for seed in seeds):
                raise ValueError('use --confirmation for held-out seeds')
            precision = resolve_precision(config.device, config.precision)
            model, vocab = load_policy(args.checkpoint, device=config.device)
            reference, reference_vocab = load_policy(config.sft_run, config.sft_step, device=config.device)
            if vocab.id_to_token != reference_vocab.id_to_token:
                raise ValueError('evaluation policy vocabularies differ')
            if args.confirmation:
                expected = list(range(config.confirmation_seed_start,
                                      config.confirmation_seed_start + config.confirmation_seed_count))
                if seeds != expected:
                    raise ValueError('confirmation requires the exact configured held-out seed manifest')
                from .checkpoint import resolve_checkpoint
                if args.checkpoint.resolve() != resolve_checkpoint(Path(config.output_dir), 'best').resolve():
                    raise ValueError('confirmation must use the development-selected best checkpoint')
                marker = Path(config.output_dir) / 'confirmation_started.json'
                with marker.open('x') as stream:
                    json.dump(dict(checkpoint=str(args.checkpoint.resolve()), seeds=seeds), stream)
            rows, result = evaluate_checkpoint(model, vocab, reference, seeds=seeds,
                  output_dir=args.output_dir, parallel_envs=config.collection.parallel_envs,
                  inference_batch=config.collection.inference_batch,
                  replay_limit=config.collection.keep_replays, collection=config.collection, precision=precision)
            if args.confirmation:
                baseline_rows, baseline = evaluate_checkpoint(reference, reference_vocab, reference, seeds=seeds,
                   output_dir=args.output_dir / 'sft_baseline', parallel_envs=config.collection.parallel_envs,
                   inference_batch=config.collection.inference_batch,
                   replay_limit=config.collection.keep_replays, collection=config.collection, precision=precision)
                result['paired_vs_sft'] = paired_bootstrap(rows, baseline_rows)
                write_json(args.output_dir / 'confirmation.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
