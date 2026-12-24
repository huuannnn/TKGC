"""Time real training steps on a disposable model. Run from the TKGC directory."""
import argparse
import tempfile
import time
from types import SimpleNamespace

import torch

from datasets.dataset import TKGDataset
from profiling.notebook import notebook_model
from training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='ICEWS18')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--steps', type=int, default=10, help='Consecutive full-history train snapshots')
    parser.add_argument('--profile', action='store_true', help='Profile one extra step after timing')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Use --device cpu for a CPU smoke test.')
    torch.manual_seed(17)
    ns = notebook_model()
    cfg = dict(ns['dataset_config'], dataset=args.dataset)
    ds, _, _ = TKGDataset.build_splits_and_update_config(cfg)
    start = next(i for i in range(len(ds)) if len(ds[i][6]) == cfg['max_global_len'])
    if not 0 < args.steps <= len(ds) - start:
        parser.error(f'Choose --steps between 1 and {len(ds) - start}.')
    model = ns['Model'].from_config(ns['model_config'], cfg, ds.num_nodes, ds.num_rels)
    with tempfile.TemporaryDirectory() as tmp:
        log = SimpleNamespace(get_log_dir=lambda: tmp, log=lambda *args: None)
        trainer = Trainer(model, log, ns['model_config'], dict(ns['train_config'], device=args.device), cfg)
        device = trainer.device
        model.train()
        batches = [ds.collate_fn([ds[i]]) for i in range(start, start + args.steps)]
        queries = sum(len(b[2][0]) for b in batches)
        print(args.dataset, torch.__version__, torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')
        print(f'Train snapshot indices [{start}, {start + args.steps}), {queries} queries per pass')

        def step(batch):
            return trainer._step(batch, train=True, _return_tensor=True)

        for label in ('warmup', 'timed'):
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            begin = time.perf_counter()
            nll = torch.stack([step(batch) for batch in batches])
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - begin
            if not torch.isfinite(nll).all():
                raise FloatingPointError('Non-finite training monitor')
            peak = f' | peak {torch.cuda.max_memory_allocated(device)/2**30:.3f} GiB' if device.type == 'cuda' else ''
            print(f'{label} | {elapsed*1000/args.steps:.2f} ms/step | {queries/elapsed:.1f} queries/s{peak}')
        if args.profile:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == 'cuda':
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(activities=activities) as prof:
                step(batches[0])
            events = prof.key_averages()
            print(events.table(sort_by='self_cpu_time_total', row_limit=15))
            if device.type == 'cuda':
                print(events.table(sort_by='self_cuda_time_total', row_limit=15))
            print('Operator counts for the extra step, including profiler overhead')
            for e in events:
                if any(k in e.key for k in ('Synchronize', 'Memcpy', '_local_scalar_dense', 'nonzero', 'clone', 'detach')):
                    print(e.key, e.count)


if __name__ == '__main__':
    main()
