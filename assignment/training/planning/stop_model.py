"""Fit StoppingAgent's tower-count probe and continuation-value table from evaluate.py --trace runs.

The probe is softmax regression from the world-model latent to the tower count (0-4), fitted on a
random 80% of episodes and scored on the rest. value[k, b] is the mean final stable count of rows
with count k in time bin b, kept only where at least --min-episodes episodes contribute; elsewhere
it is set to k, which makes the stop gain zero there.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

K = 5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('traces', nargs='+', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bin', type=int, default=200, help='Control steps per value-table time bin')
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--min-episodes', type=int, default=5)
    p.add_argument('--weight-decay', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--episodes', type=int, nargs=2, default=None, help='Fit only on episode indices in [start, stop)')
    args = p.parse_args()

    parts, offset = [], 0
    for path in args.traces:
        with np.load(path) as f:
            parts.append((f['step'][:, 0], f['count'][:, 0], f['z'], f['episode']+offset, f['stable_count'][f['episode']]))
            offset += len(f['stable_count'])
    step, count, z, episode, final = (np.concatenate(x) for x in zip(*parts))
    if args.episodes:
        keep = (episode >= args.episodes[0]) & (episode < args.episodes[1])
        step, count, z, final = step[keep], count[keep], z[keep], final[keep]
        episode = np.unique(episode[keep], return_inverse=True)[1]
        offset = int(episode.max())+1

    bins = step//args.bin
    B = args.horizon//args.bin+1
    total, rows = np.zeros((K, B)), np.zeros((K, B))
    np.add.at(total, (count, bins), final)
    np.add.at(rows, (count, bins), 1)
    episodes = np.zeros((K, B))
    np.add.at(episodes, tuple(np.unique(np.stack([count, bins, episode]), axis=1)[:2]), 1)
    value = np.where(episodes >= args.min_episodes, total/np.maximum(rows, 1), np.arange(K)[:, None]).astype(np.float32)

    rng = np.random.default_rng(args.seed)
    held = rng.permutation(offset)[:offset//5]
    val = np.isin(episode, held)
    mu, sd = z[~val].mean(0), z[~val].std(0)+1e-6
    x, y = torch.tensor((z-mu)/sd), torch.tensor(count)
    w = torch.zeros(z.shape[1], K, requires_grad=True)
    b = torch.zeros(K, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x[~val]@w+b, y[~val])+args.weight_decay*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)

    with torch.no_grad():
        pred = (x[val]@w+b).argmax(-1).numpy()
    confusion = np.zeros((K, K), int)
    np.add.at(confusion, (count[val], pred), 1)
    print(f'{offset} episodes, {len(step)} rows; probe accuracy on {len(held)} held-out episodes: '
          f'{(pred == count[val]).mean():.3f}')
    print('confusion (rows = true count, cols = predicted):')
    print(confusion)
    print(f'value[k, b] (bins of {args.bin} steps):')
    print(np.round(value, 2))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, mu=mu.astype(np.float32), sd=sd.astype(np.float32), w=w.detach().numpy(),
             b=b.detach().numpy(), value=value, bin=args.bin)


if __name__ == '__main__':
    main()
