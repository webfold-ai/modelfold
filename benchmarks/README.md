# Offline control tests

Run from the Modelfold checkout with the matching Statfold and Apeiron source trees in sibling directories. The build uses the release-optimised Rust modules directly so a moving Git dependency cannot silently select another kernel. It does not replace the Cargo integration tests.

```sh
sh benchmarks/build_bc.sh
target/bc/gram
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for task in Hopper Walker2d HalfCheetah
do
  data="$(echo "$task" | tr '[:upper:]' '[:lower:]')_medium-v2.hdf5"
  python benchmarks/d4rl_bc.py "$data" "$task-v4"
  python benchmarks/d4rl_bc.py "$data" "$task-v4" --rust target/bc/fit_bc
done
```

The native Gram test uses 9,950 generated rows of 600 features, a fixed seed, and ridge 0.01. Worker count zero denotes the original streaming accumulation. All three arms use the same Statfold factorisation. The timer includes Gram construction and the fit timer includes both phases. Discard trial zero. Each timed result is checked against the full streaming accumulator. The CSV is one shared virtual CPU host run, with substantial scheduling noise. Compare medians, not minima.

## Behaviour cloning

The three D4RL medium-v2 HDF5 files are from [Berkeley](https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/). Verify the SHA-256 values in d4rl_bc.json. That file also records all ten raw returns per policy. No dataset or model weights are included.

Run with Python 3.12, d3rlpy 2.8.1, Torch 2.16.0 CPU, Gymnasium 1.0.0, MuJoCo 3.2.7, NumPy 2.3.5 and h5py 3.16.0. Rust 1.101.0, AMD EPYC 9V74. Use the first 90% of complete episodes for training. Respect terminal and timeout boundaries. Standardise on training observations. The Rust arm solves for every action in a single pass over the training design with a regularised intercept, using Statfold and Apeiron. The neural arm uses d3rlpy default BCConfig, seed 1, 2,000 updates of 100 samples each. The arms share available training transitions, not example presentation counts. Timings exclude data loading, preprocessing and evaluation. Rust timing covers fitting after input decoding. Neural timing includes replay sampling. The evaluator decodes both policies into bounded actions. Rust weights are evaluated by NumPy. Evaluation seeds are 500 through 509.

These are bounded BC comparisons. Gymnasium v4 dynamics and raw rewards differ from the D4RL benchmark protocol. They do not reproduce upstream IQL, CQL, Atari or AntMaze training. The linear policy is substantially weaker on all three tasks. Do not deploy it on the basis of fit time.

## Additional controls

The separate pendulum.csv captures CPU seconds for one thread, including feature construction, Gram and fit, with trial zero as warmup. The 9,950 training rows are the first 199 steps in each of 50 Pendulum-v1 episodes with reset seeds 0–49. For state (c, s, v) use normalised torque clip(-7s - 1.6v if c > 0.92 else 0.45v(15(1-c) - 0.5v²), -1, 1) and multiply by two at the environment. The 600 features are outer products of exp((c cos θ + s sin θ - 1)(24/5)²) at 24 uniform angles starting at zero and exp(-0.5((v-u)24/14)²) at 25 uniform velocities between -8 and 8 inclusive. Use centred ridge 0.01 and an unpenalised intercept. Both Rust paths use the same Statfold Cholesky. NumPy solves the augmented normal equations. Coefficient differences use the original streaming arm of this run as reference.

Native Gram medians for generated features are 967.751 ms streaming, 152.462 ms one worker, 154.454 ms four workers. The full Pendulum process CPU medians are 929.25 ms streaming, 228.48 ms one worker, 200.46 ms NumPy. Speed ratios depend on the workload and the timer.

## Short control and frozen-policy evaluation runs

control.json records the individual evaluation returns. Build with `sh benchmarks/build_bc.sh` using the companion Apeiron and Statfold branches. Run the following commands from this checkout, substituting the downloaded medium-v2 HDF5 file.

```sh
bin=target/bc/fit_control
run_task() {
  python benchmarks/policy_eval.py "$@"
  python benchmarks/policy_eval.py "$@" --rust "$bin"
  python benchmarks/policy_eval.py "$@" --paired-fqe "$bin"
}
run_task hopper --data hopper-medium-v2.hdf5
run_task walker2d --data walker2d-medium-v2.hdf5
run_task halfcheetah --data halfcheetah-medium-v2.hdf5
run_task ant
run_task breakout --cache target/bc/breakout.npz
python benchmarks/policy_eval.py breakout --cache target/bc/breakout.npz --serve
python benchmarks/policy_eval.py breakout --cache target/bc/breakout.npz --serve --rust "$bin"
```

Install Minari with D4RL/antmaze/umaze-v1 locally for ant and use MuJoCo 3.1.6 for that environment. Breakout uses ale-py 0.10.2, six RAM-derived features and locally generated scripted replay. The upstream replay download returned HTTP 403. Unassisted Breakout scores were zero. The separate serve control forces FIRE after reset and life loss and must be reported separately.

Train on 90 of the first 100 episodes with seed 1 and evaluate ten starts (500–509). The neural runs use 250 updates of 64. Rust CQL uses discrete linear critics and Rust IQL uses ten fitted passes. Continuous actions for these Rust critics use eight training-set clusters. Fit times exclude clustering and environment interaction. Algorithms and training budgets differ. Compare raw returns within each protocol only. Paired FQE compares both estimates with observed discounted returns of the same frozen d3rlpy BC policy at gamma 0.99. The short budgets substantially underestimate positive locomotion returns. No method solved AntMaze in these runs.
