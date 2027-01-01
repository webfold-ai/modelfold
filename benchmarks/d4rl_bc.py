"""Matched medium-v2 BC run. Supply an HDF5 path, Gymnasium id and Rust example binary."""
import argparse
import hashlib
import subprocess
import tempfile
import time

import d3rlpy
import gymnasium as gym
import h5py
import numpy as np


def evaluate(policy, name):
    env = gym.make(name)
    returns = []
    for seed in range(10):
        obs, _ = env.reset(seed=seed + 500)
        total = 0.
        while True:
            action = policy(obs.astype('f')[None])[0]
            obs, reward, done, truncated, _ = env.step(np.clip(action, -1., 1.))
            total += reward
            if done or truncated:
                break
        returns.append(total)
    env.close()
    return returns


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data')
    p.add_argument('env')
    p.add_argument('--rust')
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--seed', type=int, default=1)
    args = p.parse_args()
    with open(args.data, 'rb') as stream:
        print('sha256', hashlib.file_digest(stream, 'sha256').hexdigest())
    with h5py.File(args.data) as f:
        x, a, r, t, timeout = [f[k][:] for k in
            ['observations', 'actions', 'rewards', 'terminals', 'timeouts']]
    # Split by complete episodes. A timeout's last observation has no successor
    # in the d3rlpy Episode representation, so both implementations omit it.
    ends = np.flatnonzero(t | timeout) + 1
    episodes = [d3rlpy.dataset.Episode(x[i:j], a[i:j], r[i:j,None], bool(t[j-1]))
                for i,j in zip(np.r_[0,ends[:-1]],ends) if j-i > 1]
    cut = int(.9 * len(episodes))
    train, test = episodes[:cut], episodes[cut:]
    def rows(es):
        return np.concatenate([e.observations[:e.transition_count] for e in es]), np.concatenate([e.actions[:e.transition_count] for e in es])
    x, a = rows(train)
    xt, at = rows(test)
    print('shapes', x.shape, a.shape, xt.shape)
    mean, std = x.mean(0,dtype='d'), x.std(0,dtype='d').clip(1e-6)
    def norm(z):
        return ((z-mean)/std).astype('f')
    def report(predict, seconds):
        error = np.sqrt(np.mean((np.clip(predict(xt),-1.,1.)-at)**2))
        scores = evaluate(predict,args.env)
        print('RESULT',args.env,seconds,error,np.mean(scores), scores,flush=True)
    if args.rust:
        with tempfile.TemporaryDirectory() as d:
            np.column_stack((norm(x),a)).astype('<f4').tofile(d+'/rows')
            subprocess.run([args.rust,str(x.shape[1]),str(a.shape[1]),d+'/rows',d+'/weights'],check=True)
            weights=np.fromfile(d+'/weights','<f8').reshape(x.shape[1]+1,-1)
            report(lambda z:norm(z)@weights[:-1]+weights[-1],None)
        return
    d3rlpy.seed(args.seed)
    count = len(x)
    del x, a, episodes, test
    ds = d3rlpy.dataset.ReplayBuffer(d3rlpy.dataset.InfiniteBuffer(), episodes=[
        d3rlpy.dataset.Episode(norm(e.observations),e.actions,e.rewards,e.terminated) for e in train])
    del train
    assert ds.transition_count == count
    model=d3rlpy.algos.BCConfig().create(device=False)
    model.build_with_dataset(ds)
    start=time.perf_counter()
    for _ in range(args.steps):
        model.update(ds.sample_transition_batch(100))
    report(lambda z:model.predict(norm(z)),time.perf_counter()-start)


if __name__ == '__main__':
    main()
