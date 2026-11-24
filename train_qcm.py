import os
import yaml
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
import torch
from datetime import date, datetime

from fqf_iqn_qrdqn.agent import QRQCMAgent, IQCMAgent, FQCMAgent
from alphagen.data.expression import Feature, FeatureType, Ref, StockData
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen.models.alpha_pool import AlphaPool
from alphagen.rl.env.wrapper import AlphaEnv


def run(args):

    # torch.cuda.set_device(args.cuda)
    config_path = os.path.join('qcm_config', f'{args.model}.yaml')

    with open(config_path) as f:
        config = yaml.load(f, Loader=yaml.SafeLoader)

    if args.num_steps is not None:
        config['num_steps'] = args.num_steps
    if args.start_steps is not None:
        config['start_steps'] = args.start_steps
    if config['start_steps'] < config['batch_size'] + config['multi_step'] - 1:
        raise ValueError('Replay warm-up is too short for one full minibatch')
    if config['num_steps'] <= config['start_steps']:
        raise ValueError('Training budget must exceed replay warm-up')
    if args.qlib_dir:
        os.environ['ALPHAQCM_QLIB_DIR'] = args.qlib_dir

    device = torch.device(args.device)
    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -20) / close - 1
    if os.environ.get('ALPHAX_PROTOCOL') == 'plan8-v1':
        from alphax_benchmark.data import target as benchmark_target
        target = benchmark_target(target)
    train_start, train_end, valid_start, valid_end = map(date.fromisoformat, (
        args.train_start, args.train_end, args.valid_start, args.valid_end))
    if not train_start <= train_end < valid_start <= valid_end:
        raise ValueError('Training and validation intervals must be disjoint and ordered')

    data_train = StockData(args.instruments, args.train_start, args.train_end, device=device, label_horizon=20)
    data_valid = StockData(args.instruments, args.valid_start, args.valid_end, device=device, label_horizon=20)
    train_calculator = QLibStockDataCalculator(data_train, target)
    valid_calculator = QLibStockDataCalculator(data_valid, target)
    test_calculator = None
    if not args.validation_only:
        data_test = StockData(args.instruments, args.test_start, args.test_end, device=device)
        test_calculator = QLibStockDataCalculator(data_test, target)
    train_pool = AlphaPool(capacity=args.pool,
                           calculator=train_calculator,
                           ic_lower_bound=None,
                           l1_alpha=5e-3)
    train_env = AlphaEnv(pool=train_pool, device=device, print_expr=True)

    train_env.action_space.seed(args.seed)

    # Specify the directory to log.
    name = args.model
    time = datetime.now().strftime("%Y%m%d-%H%M")
    if name in ['qrdqn', 'iqn']:
        log_dir = os.path.join('AlphaQCM_data/alpha_logs',
                           f'pool_{args.pool}_QCM_{args.std_lam}',
                           f"{name}-seed{args.seed}-{time}-N{config['N']}-lr{config['lr']}-per{config['use_per']}-gamma{config['gamma']}-step{config['multi_step']}")
    elif name == 'fqf':
        log_dir = os.path.join('AlphaQCM_data/alpha_logs',
                           f'pool_{args.pool}_QCM_{args.std_lam}',
                           f"{name}-seed{args.seed}-{time}-N{config['N']}-lr{config['quantile_lr']}-per{config['use_per']}-gamma{config['gamma']}-step{config['multi_step']}")

    if args.output_dir:
        log_dir = args.output_dir
    agent_type = {'qrdqn': QRQCMAgent, 'iqn': IQCMAgent, 'fqf': FQCMAgent}[name]
    with torch.cuda.device(device) if device.type == 'cuda' else nullcontext():
        agent = agent_type(env=train_env, valid_calculator=valid_calculator,
                           test_calculator=test_calculator, log_dir=log_dir,
                           seed=args.seed, std_lam=args.std_lam, cuda=device.type == 'cuda', **config)
        agent.run()
        if args.validation_only:
            if os.environ.get('ALPHAX_PROTOCOL') == 'plan8-v1':
                agent.evaluate()  # Include the final pool in native validation-IC selection.
            pool = train_pool.to_dict()
            if not pool['exprs'] or not agent.learning_steps:
                raise RuntimeError('Run produced no formulas or optimizer updates')
            output = Path(log_dir)
            agent.save_models(str(output / 'model' / 'final'))
            (output / 'pool.json').write_text(json.dumps(pool, indent=2) + '\n')
            summary = {'steps': agent.steps, 'learning_updates': agent.learning_steps,
                       'training_days': data_train.n_days, 'validation_days': data_valid.n_days,
                       'target_sync_count': getattr(agent, 'target_sync_count', None),
                       'mask_diagnostics': getattr(agent, 'mask_diagnostics', None),
                       'pool_diagnostics': getattr(train_pool, 'plan9_counts', None)}
            (output / 'run.json').write_text(json.dumps(summary, indent=2) + '\n')
            print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('qrdqn', 'iqn', 'fqf'), default='qrdqn')
    parser.add_argument('--qlib-dir')
    parser.add_argument('--instruments', default='all')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--train-start', default='2010-01-01')
    parser.add_argument('--train-end', default='2019-12-31')
    parser.add_argument('--valid-start', default='2020-01-01')
    parser.add_argument('--valid-end', default='2020-12-31')
    parser.add_argument('--test-start', default='2021-01-01')
    parser.add_argument('--test-end', default='2022-12-31')
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--num-steps', type=int)
    parser.add_argument('--start-steps', type=int)
    parser.add_argument('--output-dir')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--pool', type=int, default=20)
    parser.add_argument('--std-lam', type=float, default=1.0)
    args = parser.parse_args()
    run(args)
