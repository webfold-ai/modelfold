"""Small CPU control study. Runs on actual replay, separate from published scores."""
import argparse, json, time, pathlib, subprocess
import numpy as np
import gymnasium as gym
import h5py

def ant_obs(o):
    return np.concatenate([o['observation'],o['desired_goal']],-1).astype('f')

def load(task):
    if task=='ant':
        import minari
        data=minari.load_dataset('D4RL/antmaze/umaze-v1')
        env=data.recover_environment()
        eps=[]
        for i,ep in enumerate(data):
            if i==100:break
            eps.append((ant_obs(ep.observations),ep.actions.astype('f'),ep.rewards.astype('f'),bool(ep.terminations[-1])))
        return env,eps,ant_obs
    if task=='breakout':
        import ale_py
        gym.register_envs(ale_py)
        env=gym.make('ALE/Breakout-v5',obs_type='ram',frameskip=4,repeat_action_probability=0.25)
        # Ball and paddle coordinates from the emulator, with velocity represented by previous coordinates.
        prev=None
        def obs(o):
            nonlocal prev
            now=o[[99,101,72]].astype('f')
            result=np.r_[now,now-(prev if prev is not None else now)]
            prev=now
            return result
        def reset_obs(o):
            nonlocal prev
            if o is None:prev=None;return
            return obs(o)
        if args.cache and args.cache.exists():
            with np.load(args.cache,allow_pickle=False) as cache:
                return env,[(cache[f'x{i}'],cache[f'a{i}'],cache[f'r{i}'],bool(cache[f't{i}'])) for i in range(100)],reset_obs
        eps=[]
        rng=np.random.default_rng(42)
        for i in range(100):
            raw,_=env.reset(seed=i);prev=None
            x=[obs(raw)];a=[];r=[]
            for _ in range(2000):
                # Mixed demonstration policy with random actions and explicit FIRE.
                dx=x[-1][0]-x[-1][2]
                act=1 if rng.random()<0.15 else int(rng.integers(4)) if rng.random()<0.3 else (2 if dx>0 else 3)
                raw,reward,end,tr,_=env.step(act)
                a.append([act]);r.append(reward);x.append(obs(raw))
                if end or tr:break
            eps.append((np.array(x),np.array(a,'i'),np.array(r,'f'),end))
        if args.cache:
            np.savez(args.cache,**{f'{label}{i}':value for i,ep in enumerate(eps) for label,value in zip('xart',ep)})
        return env,eps,reset_obs
    name={'hopper':'Hopper','walker2d':'Walker2d','halfcheetah':'HalfCheetah'}[task]
    env=gym.make(name+'-v4')
    eps=[]
    with h5py.File(args.data) as f:
        ends=np.flatnonzero(f['terminals'][:]|f['timeouts'][:])[:100]+1
        for i,j in zip(np.r_[0,ends[:-1]],ends):
            if j-i>1:
                eps.append((np.vstack([f['observations'][i:j],f['next_observations'][j-1]]),f['actions'][i:j],f['rewards'][i:j],bool(f['terminals'][j-1])))
    return env,eps,lambda o:o

p=argparse.ArgumentParser()
p.add_argument('task')
p.add_argument('--data')
p.add_argument('--rust')
p.add_argument('--paired-fqe')
p.add_argument('--cache',type=pathlib.Path)
p.add_argument('--serve',action='store_true',help='Breakout control with scripted FIRE after reset and lost lives')
p.add_argument('--steps',type=int,default=250)
p.add_argument('--seed',type=int,default=1)
args=p.parse_args()
if args.serve and (args.task!='breakout' or args.paired_fqe):p.error("scripted serves only apply to standalone Breakout control")
task=args.task
disc=task=='breakout'
env,eps,obs=load(task)
# Match d3rlpy's timeout convention without crossing episode boundaries.
eps=[(x[:len(a)-int(not t)+1],a[:len(a)-int(not t)],r[:len(a)-int(not t)],t) for x,a,r,t in eps]
train=eps[:90]
x=np.concatenate([e[0][:-1] for e in train])
m=x.mean(0,dtype='d');s=x.std(0,dtype='d').clip(1e-5)
def norm(x):return ((x-m)/s).astype('f')
def actions(y):return np.asarray(y,dtype='i' if disc else 'f')
print('DATA',task,len(x),len(eps),m.shape,flush=True)
def report(name,seconds,policy,fqe=None):
    scores=[];discounted=[];values=[]
    for i in range(10):
        raw,_=env.reset(seed=500+i)
        if disc:obs(None)
        z=norm(obs(raw))[None]
        a=policy(z)
        if fqe is not None:values.append(float(fqe(z,a)))
        total=ret=0.
        fire=3 if args.serve and disc else 0
        lives=env.unwrapped.ale.lives() if disc else 0
        for step in range(2000):
            action=int(a.ravel()[0]) if disc else np.clip(a[0],-1,1)
            if fire:
                action=1
                fire-=1
            raw,reward,done,truncated,_=env.step(action)
            if disc and args.serve:
                remaining=env.unwrapped.ale.lives()
                if remaining<lives:fire=3
                lives=remaining
            ret+=float(reward)*.99**step;total+=float(reward)
            if done or truncated:break
            z=norm(obs(raw))[None]
            a=policy(z)
        scores.append(total);discounted.append(ret)
    print('RESULT',json.dumps(dict(task=task,scripted_serve=args.serve,algorithm=name,seed=args.seed,train_rows=len(x),seconds=seconds,returns=scores,discounted=discounted,fqe=values)),flush=True)
if args.rust:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)
        with (path/'data').open('wb') as stream:
            for states,acts,rewards,term in train:
                terminal=np.zeros((len(acts),2));terminal[-1,int(not term)]=1.
                np.column_stack([norm(states[:-1]),norm(states[1:]),acts,rewards,terminal]).astype('<f4').tofile(stream)
        logged=np.concatenate([ep[1] for ep in train])
        rng=np.random.default_rng(args.seed)
        if disc:
            codes=logged.ravel()
            centers=np.arange(4)[:,None]
        else:
            from sklearn.cluster import KMeans
            cluster=KMeans(n_clusters=8,n_init=1,random_state=args.seed).fit(logged)
            codes=cluster.labels_
            centers=cluster.cluster_centers_
        codes.astype('<f4').tofile(path/'codes')
        rng.integers(len(logged),size=64*args.steps).astype('<f4').tofile(path/'samples')
        subprocess.run([args.rust,str(path),str(len(m)),str(logged.shape[1]),str(len(centers))],check=True)
        for f in sorted(path.glob('*.json')):
            obj=json.loads(f.read_text())
            w=np.array(obj['policy']).reshape(len(m)+1,-1)
            def predict(z):
                result=z@w[:-1]+w[-1]
                if disc:return result.argmax(1)
                return result if f.stem=='rust_bc' else centers[result.argmax(1)]
            report(f.stem,obj['seconds'],predict)
else:
    import d3rlpy as rl
    enc=rl.models.encoders.VectorEncoderFactory(hidden_units=[64,64])
    ds=rl.dataset.ReplayBuffer(rl.dataset.InfiniteBuffer(),episodes=[
        rl.dataset.Episode(norm(o[:-1] if term else o),actions(a if term else np.vstack([a,a[-1]])),(r if term else np.r_[r,0.]).astype('f')[:,None],term) for o,a,r,term in train])
    assert ds.transition_count==len(x)
    if disc:
        configs=[rl.algos.DiscreteBCConfig(encoder_factory=enc),rl.algos.DiscreteCQLConfig(encoder_factory=enc,target_update_interval=25)]
    else:
        shared=dict(actor_encoder_factory=enc,critic_encoder_factory=enc)
        configs=[rl.algos.BCConfig(encoder_factory=enc),rl.algos.IQLConfig(value_encoder_factory=enc,**shared),rl.algos.CQLConfig(n_action_samples=4,**shared)]
    def train_model(model):
        model.build_with_dataset(ds)
        start=time.perf_counter()
        for i in range(args.steps):model.update(ds.sample_transition_batch(64))
        return time.perf_counter()-start
    for cfg in configs:
        rl.seed(args.seed)
        model=cfg.create(device=False)
        dt=train_model(model)
        name=cfg.get_type()
        predict_value=None
        if cfg is configs[0] and not args.serve:
            fqe=(rl.ope.DiscreteFQE if disc else rl.ope.FQE)(algo=model,config=rl.ope.FQEConfig(encoder_factory=enc,target_update_interval=25),device=False)
            print('FQE_SECONDS',train_model(fqe),flush=True)
            predict_value=lambda z,a:fqe.predict_value(z,a).item()
        report(name,dt,model.predict,predict_value)
        if cfg is configs[0] and args.paired_fqe:
            import tempfile
            def joint(z,a):
                return np.column_stack((z,np.eye(4)[a.astype(int).ravel()] if disc else a))
            with tempfile.TemporaryDirectory() as tmp:
                path=pathlib.Path(tmp)
                with (path/'fqe').open('wb') as stream:
                    for o,a,r,t in train:
                        z=norm(o)
                        prev=joint(z[:-1],a)
                        nxt=joint(z[1:],model.predict(z[1:]))
                        terminal=np.zeros(len(a));terminal[-1]=t
                        np.column_stack((prev,nxt,r,terminal)).astype('<f4').tofile(stream)
                subprocess.run([args.paired_fqe,tmp,str(prev.shape[1]),'0','0','fqe'],check=True)
                obj=json.loads((path/'rust_fqe.json').read_text())
                w=np.array(obj['policy'])
                estimates=[]
                for i in range(10):
                    raw,_=env.reset(seed=500+i)
                    if disc:obs(None)
                    z=norm(obs(raw))[None]
                    estimates.append(float((joint(z,model.predict(z))@w[:-1]+w[-1]).item()))
                print('RUST_FQE',json.dumps(dict(seconds=obj['seconds'],estimates=estimates)),flush=True)
            break
