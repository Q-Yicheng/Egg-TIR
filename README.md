# Egg-TIR

**Controlled agentic reinforcement learning on one or two GPUs.**

[简体中文](README.zh-CN.md) · [Engineering report](TECHNICAL_REPORT.md)

![An editorial illustration of symbol tiles, a reversal station, a document index and a state dial connected by a feedback loop](docs/assets/egg-tir-editorial.webp)

Egg-TIR starts with string reversal and turns it into a controlled test of language-model decisions. An agent can reverse a string directly, choose whether to use a tool for a span, or execute a chain whose next argument first becomes available in a tool observation. The verifier knows the exact answer and, when the task calls for interaction, the evidence required to accept it.

The reference experiment compares a frozen SFT policy with **REINFORCE, RLOO, GRPO, and PPO** at matched rollout budgets. For each seed, the algorithms share a 25.1M-parameter SFT checkpoint and the same held-out evaluation cases. A single L40S runs the matrix serially. Two cards run independent benchmark-and-seed jobs side by side. The datasets, expert traces, and tools run locally.

## First run

Use Python 3.10 or later and CUDA-enabled PyTorch on a GPU with BF16 support. Install into your PyTorch environment.

```bash
python -m pip install -e '.[test]'
python -m pytest -q

egg-tir suite --config configs/experiments/reverse-pilot.yaml \
  --output runs/reverse-pilot --device cuda:0
```

The pilot uses one seed, 250 SFT updates, and four RL iterations per arm. It evaluates the frozen baseline and three standard objectives on the development split under clean and fault-injected calls. The generated `report.md` includes per-stratum accuracy, tool usage, paired deltas, and GPU telemetry. Resolved settings, checkpoints, and exact evaluation traces remain in the same run directory.

## From a tool trace to a policy update

![An actual successful reversal trace with sampled actions, injected observations, and the mask used for policy replay](docs/assets/trajectory-to-update.webp)

The policy samples a response one token at a time. A completed `<CALL>` runs a tool against the episode's private state. The engine appends the tool's `<OBS>` and continues generation. In a reversal chain, the numeric result of `LOC` becomes the start of the next interval. The final `<ANS>` is scored against the generated answer key and the episode's recorded tool progress.

The learner replays the whole sequence so future actions still see past observations. Only policy-generated tokens contribute action log-probabilities to the loss. The terminal reward, including any call cost and format bonus, feeds the advantage estimator. RLOO and GRPO compare several responses to the same task. PPO uses a value head to estimate advantages along the action sequence. The trace above comes from the frozen pilot policy, and the update panel shows how an equivalent training trajectory is consumed. [Rollout engine](src/egg_tir/rollout.py) · [Policy objectives](src/egg_tir/algorithms.py)

## How the tasks are built

![The construction of three synthetic worlds using a digit string and hidden key, a catalog with a hidden reference, and a transaction that can be retried](docs/assets/task-design.webp)

| Family | What is generated | What the verifier checks |
| --- | --- | --- |
| **Direct reversal** | Sample a string from the configured alphabet and length range. Give it an empty tool registry. | Exact reversed string. |
| **Span reversal** | Sample a string and a visible, zero-based, half-open interval. Make `REV` available. | Exact transformed string computed directly or with the tool. |
| **Reversal chain** | Generate an initial interval and choose a hidden two-character key from the intermediate string. In the prompt, expose the first interval and the final length. `LOC` reveals the key's position. | Ordered `REV → LOC → REV` execution and the exact final string. |
| **Multi-hop retrieval** | Generate an index, a target record and two distractors. The index reveals the reference needed to discover the target. | The target record was opened and the answer matches its code. |
| **Stateful execution** | Generate a job, a write value and a receipt. Run `START → WRITE → COMMIT` in a private state machine. Inject faults before mutation. | An ordered commit and a correct receipt. |

A seeded content hash partitions tasks into `sft`, `train`, `dev`, and `test`. Identical prompts stay together even when their hidden state differs. Reversal exposes sampling weights for the three strata. Evaluation uses distinct cases, fixed episode seeds, and optional stratum balancing. The production matrix repeats held-out cases with clean calls, transient `ERR`/`TOUT`, and tools disabled. The tool-disabled control makes chain success impossible by construction.

## What the pilot measured

![Exact successes across direct, span, and chain reversal for SFT, RLOO, GRPO, and PPO, under clean and transient calls on one L40S](docs/assets/reversal-pilot.webp)

The frozen SFT policy solved **6 of 12** chain cases under clean calls and **1 of 12** with transient faults. It solved **4 of 12** direct cases in both conditions. All arms saw the same 36 development cases. The single seed and four RL updates per arm give an engineering check and a view of failure modes. [Measured results and GPU runtime profile](TECHNICAL_REPORT.md)

## Plan the complete comparison

```bash
# Inspect the resolved plan without starting GPU work.
egg-tir suite --config configs/experiments/reverse-l40s.yaml \
  --output runs/reverse-study --dry-run

# Serial on one card.
egg-tir suite --config configs/experiments/reverse-l40s.yaml \
  --output runs/reverse-study --device cuda:0

# Parallel independent jobs. Use a fresh output directory for a different pool.
egg-tir suite --config configs/experiments/reverse-l40s.yaml \
  --output runs/reverse-study-dual --devices cuda:0 cuda:1
```

| Matrix | Training seeds | Arms and conditions |
| --- | ---: | --- |
| `reverse-pilot.yaml` | 1 | SFT baseline, RLOO, GRPO, PPO. Clean and transient faults. |
| `reverse-l40s.yaml` | 3 | SFT baseline and four RL objectives. Clean, transient faults, and tools disabled. |
| `agentic-l40s.yaml` | 3 per environment | Separate search and stateful experiments. Clean and fault conditions, plus a tight-budget stateful condition. |

The production reversal recipe uses 1,200 SFT steps per seed, 180 iterations per RL arm, 32 questions × 8 responses per iteration, and 192 held-out cases per condition. Use `dev` while changing a recipe and reserve `test` for the comparison you intend to report. The engineering report records which workloads were actually run.

## GPU execution

- **Bound rollout and learner memory independently.** `rollout_batch_size` caps the active KV rows. The engine uses BF16 cache storage sized to reachable context and separates long observation chunks from ordinary decoding when warranted. `learner_microbatch_size` caps the differentiable replay batch.
- **Preserve full-batch targets.** The trainer computes advantages before splitting learner microbatches and accumulates gradients with the objective's response or action denominator before stepping the optimizer.
- **Check numerical drift before updating.** Replay uses the sampled actions' support and temperature. If the BF16 log-probability check exceeds its tolerance, the trainer can restore the sampling streams and recollect the batch in FP32.
- **Measure the operating cost.** Logs separate generation, tools, and learner phases and report CUDA allocation and reservation independently. BF16 compute keeps model parameters and AdamW state in FP32.

## Artifacts, recovery, and extensions

Each suite records a software and device manifest, resolved settings, stage commands, warm-start digests, training metrics, episode traces, and artifact checksums. It writes Markdown and JSON reports. Pairing uses the same seed and case across algorithms. With multiple training seeds the report shows uncertainty across seeds.

Rerun the same suite command and output directory after an interruption. Completed stages are reused after checksum verification. Periodic checkpoints restore the model, optimizer, sampling streams, and reference policy when enabled. Changing the source, settings, or device pool calls for a new output directory. To rebuild the summary, run `egg-tir report --output runs/reverse-study`.

For standalone work use `egg-tir sft`, `egg-tir train`, or `egg-tir eval`. Pass `--save-every N` to save restart state. Resume with `--resume path/to/checkpoint.state.pt` and set `--steps` to the total target. Use `--checkpoint` for a fresh warm start or evaluation.

Register a handler with `ToolRegistry` to add a tool, or implement `Environment` and `Episode` to add a domain. Register an `Algorithm` with `prepare` and `loss` to add an objective. Custom reductions can supply a denominator for accumulation. The CLI loads registrations with `--plugin`. [Environment and tool example](examples/custom_environment.py) · [Algorithm example](examples/custom_algorithm.py)

### Background and license

Controlled policy-gradient experiments in [Google DeepMind’s Egg](https://github.com/google-deepmind/egg) inspired the use of small synthetic tasks. For standard objectives see [REINFORCE and RLOO](https://arxiv.org/abs/2402.14740), [GRPO](https://arxiv.org/abs/2402.03300), [PPO](https://arxiv.org/abs/1707.06347), and [GAE](https://arxiv.org/abs/1506.02438).

Released under [Apache-2.0](LICENSE).
