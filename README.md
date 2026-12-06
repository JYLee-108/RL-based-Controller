# Lyapunov-constrained offline RL: generator 제어

제어 없이 불안정한 SMIB (single-machine infinite-bus) power system을 offline RL (CQL-SAC)로 안정화하는 코드와 dataset입니다.
Critic을 value function이자 Lyapunov function으로 사용하고, Lyapunov 조건 (Ω 밖에서 0.5 s마다 감소, Ω 안에서는 유지)을
constrained MDP의 constraint로 학습합니다.

## 1. 구성

```
train_cql_lyap_nstep_eval.py   training + seed evaluation (Python 3, PyTorch)
actor_015000.pt                best model actor (training step 15 000)
critic_015000.pt               best model critic (training step 15 000)
export.npz                     best model을 학습한 run의 상수 (cost scale C_s 등)
dataset/                       PSS/E episode 1000개 (ep_00000.npz … ep_00999.npz), dataset_index.csv, dataset_meta.txt
smib_model.py                  plant model (NumPy) — PSS/E script들이 import
build_smib_case.py             PSS/E SMIB case 생성
validate_vs_psse.py            Python model과 PSS/E 비교
generate_dataset.py            dataset/ 생성
smib.raw, smib.dyr             PSS/E case file (build_smib_case.py 출력)
```

- Training과 evaluation: `train_cql_lyap_nstep_eval.py`와 `dataset/`만 있으면 됩니다.
- 학습된 model 사용·평가: 여기에 `actor_015000.pt`, `critic_015000.pt`, `export.npz`가 추가로 필요합니다.
- PSS/E script 4개와 `smib_model.py`, `smib.raw`, `smib.dyr`는 dataset을 새로 만들 때만 필요합니다. 아울러 데이터생성에는 PSS/e 라는 상업용 소프트웨어가 필요하여, 코드는 올리되 데이터와 함께 올렸습니다.



## 2. 실행

Repository 최상위 폴더에서 실행합니다. `dataset/`은 script와 같은 폴더에 있어야 합니다.

### 2.1 Training + seed evaluation

```
python train_cql_lyap_nstep_eval.py
```

- 15000 training step을 학습하고, 5000 step마다 evaluation과 checkpoint 저장을 합니다.
- 학습이 끝나면 seed evaluation을 이어서 실행합니다 (3.3).
- 결과는 `runs/run_nstep_001/`에 저장됩니다. 다른 폴더를 쓰려면 script 위쪽의 `RUN_DIR`를 바꿉니다.
  기존 run 폴더를 지정하면 그 안의 file을 덮어씁니다.


### 3.2 Option

| Option | 의미 |
|---|---|
| `--steps N` | training step 수 변경 (예: `--steps 2000`으로 짧은 test) |
| `--cuda` / `--cpu` | GPU 또는 CPU 강제 (기본: GPU가 있으면 GPU) |
| `--no-seed-eval` | training만 하고 seed evaluation은 생략 |
| `--eval-only` | training 없이 기존 run을 evaluation |
| `--run-dir PATH` | 사용할 run 폴더 (`--eval-only`와 함께 사용) |
| `--eval-seeds N` | evaluation seed 수 (기본 20) |
| `--workers N` | seed evaluation의 process 수 (기본 1; 늘리면 거의 비례해서 빨라짐) |

예:

```
python train_cql_lyap_nstep_eval.py --steps 2000 --cpu --no-seed-eval    # 동작 확인용 짧은 training
python train_cql_lyap_nstep_eval.py --cuda                                # GPU로 전체 training
```

### 3.3 학습한 run 전체 evaluation (`--eval-only`)

Training으로 만든 run 폴더 (`checkpoints/`와 `train_log.csv`가 있는 폴더)를 다시 평가할 때 씁니다.

```
python train_cql_lyap_nstep_eval.py --eval-only --run-dir runs/run_nstep_002 --workers 4
```

- Run 폴더의 `train_log.csv`에서 region score가 가장 낮은 checkpoint를 자동으로 선택합니다.
- Validation episode의 start state를 seed마다 20개 뽑아 (random 10개 + V_ref 상위 10 % 중 10개) 10 s closed loop을
  Python nominal model로 실행합니다. 모든 controller가 같은 start state를 씁니다.
- 비교 controller:
  - 선택된 checkpoint + N-step safety filter
  - u = 0, saturated LQR
  - 같은 policy에서 filter 없음 / 매 step filter
  - 저장된 모든 checkpoint (seed 10개)
- Seed별로 평균을 낸 뒤, seed 간 mean과 95 % confidence interval을 계산합니다.

### 3.4 Best model (`actor_015000.pt`, `critic_015000.pt`) evaluation

아래 script를 `eval_checkpoint.py`로 저장하고 최상위 폴더에서 실행합니다 (`python eval_checkpoint.py`).
`dataset/`이 필요합니다 (validation start state를 training과 같은 방식으로 다시 뽑기 위해).

```python
import math
import numpy as np
import torch
import train_cql_lyap_nstep_eval as T

torch.set_num_threads(1)

critic_path = 'critic_015000.pt'
actor_path = 'actor_015000.pt'
Cs = float(np.load('export.npz')['Cs'])                       # cost scale C_s (174.5)
n_seeds = 20                                                  # evaluation seed 수
filter_mode = 'nstep'                                         # 'nstep', 'off', 'every_step'

m = T.Plant()
P = m.reference_lyapunov(alpha=T.ALPHA)
dt = m.p['delt'] * m.p['steps_per_ctrl']
rho = math.exp(-T.ALPHA * T.NSTEP_N * dt)

# validation state: training과 같은 split
rng = np.random.RandomState(T.SEED)
rng.randn(64, T.N_STATES)
rng.uniform(-m.p['umax'], m.p['umax'], 64)
eps = T.load_dataset(m)
_, va_idx = T.split_episodes(eps, rng)
Xv = T.transitions(eps, va_idx)[0]
E = Xv - m.x_star
E[:, 0] = np.arctan2(np.sin(E[:, 0]), np.cos(E[:, 0]))
Vrv = np.einsum('ij,jk,ik->i', E, P, E)

spec = dict(kind='policy', filter=filter_mode, critic=critic_path, actor=actor_path)
mc, ctrl = T.build_controller(spec, Cs, rho, dt)
per_seed = []
for s in range(n_seeds):
    runs = [T.rollout_seed(mc, ctrl, x0, dt, rho) for x0 in T.seed_starts(Xv, Vrv, s)]
    per_seed.append(T.summarize_seed(runs))
    print('seed %d done' % s)

for k in ('reach', 'stay', 't_reach', 'final_err', 'max_angle', 'filt', 'chatter'):
    mu, ci, n = T.mean_ci([p[k] for p in per_seed])
    print('%-10s %.4g +- %.2g (n = %d)' % (k, mu, ci, n))
```

- 출력: metric별 seed 간 mean ± 95 % CI (metric 정의는 3.5). `max_angle`은 max |Δδ| [°].
- 소요 시간: N-step filter에서 seed당 약 35 s (CPU 1 process), 20 seed에 약 12 min.
- 같은 방법으로 직접 학습한 checkpoint도 평가할 수 있습니다:
  `critic_path`, `actor_path`를 `runs/<run>/checkpoints/critic_XXXXXX.pt` 등으로, `Cs`를 그 run의 `export.npz`로 바꿉니다.
- `torch.set_num_threads(1)`은 `--eval-only`와 같은 결과를 내기 위한 것입니다.
  Ω 안의 bang-bang 구간은 수치 오차에 민감해서, thread 수가 다르면 `chatter`가 조금 달라질 수 있습니다.

### 3.5 Output

Run 폴더 (`runs/run_nstep_001/` 등):

| File | 내용 |
|---|---|
| `train_log.csv` | evaluation마다 한 줄: loss, Lagrange multiplier, validation, closed-loop metric, region score |
| `checkpoints/critic_XXXXXX.pt`, `actor_XXXXXX.pt` | 5000 step마다 저장된 weight |
| `report.txt` | run 요약 |
| `certificate.txt` | sample 기반 N-step certificate |
| `export.npz` | 최종 weight (NumPy)와 상수 (x\*, scale, u_max, R_u, C_s 등) |
| `settings.txt` | 사용한 설정 전체 |
| `nan_debug.txt` | non-finite 값이 생겼을 때만 생성 |

Seed evaluation 결과 (`<run>/seed_eval/`):

| File | 내용 |
|---|---|
| `seed_eval_report.txt` | controller별 mean ± 95 % CI 표, checkpoint 비교 |
| `summary.csv` | 위 표의 숫자 |
| `per_seed.csv`, `per_run.csv` | seed별, start state별 결과 |
| `seed_comparison.png`, `filter_ablation.png`, `ckpt_seeds.png` | figure (matplotlib 필요) |

Metric: reach (Ω 도달 비율), stay (도달 후 Ω 유지 비율), t_reach (도달 시간), final |e_n| (10 s 후 normalized error),
max |Δδ| (최대 angle deviation), filter (safety filter가 input을 바꾼 step 비율), chatter (마지막 3 s 동안 input 부호 변화 비율).
Ω = {|Δδ| ≤ 1°, |Δw| ≤ 2.5 × 10⁻⁴}.

## 4. 학습된 controller 사용

Best model을 불러와 closed loop을 돌리는 예입니다.

```python
import math
import numpy as np
import torch
import train_cql_lyap_nstep_eval as T

cpu = torch.device('cpu')
m = T.Plant()
critic, actor = T.Critic(T.Features(m, cpu)), T.Actor(T.Features(m, cpu))
critic.load_state_dict(torch.load('critic_015000.pt'))
actor.load_state_dict(torch.load('actor_015000.pt'))
cost = T.Cost(m, m.p['umax'])
cost.Cs = float(np.load('export.npz')['Cs'])

dt = m.p['delt'] * m.p['steps_per_ctrl']
h = m.p['delt'] / 2.0
rho = math.exp(-T.ALPHA * T.NSTEP_N * dt)

def controller(x):
    u, V, gV = T.policy_u(critic, actor, cost, m, x, cpu)
    if T.omega_np(m, x) or T.predict_V_after_N(m, critic, actor, cost, x, cpu, dt, h) <= rho * V:
        return u
    return T.clf_filter(m, x, u, V, gV)[0]

x = m.x_star.copy()
x[0] += math.radians(10.0)                     # angle deviation +10 deg
for k in range(300):                           # 10 s
    u = controller(x)
    for _ in range(int(round(dt / h))):
        x = m.rk4_step(x, u, h)
print('angle deviation after 10 s: %.3f deg' % math.degrees(m.error(x)[0]))
```

`controller(x)`는 plant state x (절대값)를 받아 input u를 돌려줍니다. 내부에서 deviation e = x − x\*로 바꿔 씁니다.

## 5. Dataset 새로 만들기 (선택)

PSS/E 33, `psspy`, Python 2.7이 필요합니다. 모든 script는 `smib_model.py`를 import하므로 같은 폴더에서 실행합니다.

```
python build_smib_case.py              # PSS/E case 생성: smib.raw, smib.dyr, smib_cnv.sav, smib.snp
python validate_vs_psse.py --psse      # PSS/E simulation (Python 2.7)
python validate_vs_psse.py --compare   # Python model과 비교 (Python 3, NumPy, matplotlib)
python generate_dataset.py             # dataset/ 생성 (1000 episode)
```

- `smib_cnv.sav`, `smib.snp`는 `build_smib_case.py`가 만들고, `validate_vs_psse.py`와 `generate_dataset.py`가 사용합니다.
- `generate_dataset.py`는 같은 폴더의 `dataset/`에 씁니다. 기존 dataset을 덮어쓰지 않으려면 먼저 옮겨 둡니다.
- Plant parameter는 `smib_model.py` 위쪽에서 바꿉니다. 바꾸면 trainer의 `PLANT`와 `X_STAR_EXPECTED`도 같은 값으로 바꿔야 합니다.
  Trainer는 시작할 때 f(x\*) = 0과 x\* = `X_STAR_EXPECTED`를 확인하고, 맞지 않으면 `plant check failed`로 멈춥니다.

Episode file (`ep_XXXXX.npz`) 형식:

| Key | Shape | 내용 |
|---|---|---|
| `x` | (K+1, 11) | state δ, w, E′q, ψ1d, E′d, ψ2q, V_R, E_fd, x_F, x1, x2 |
| `u` | (K,) | input (pu, machine base 1000 MVA) |
| `done` | (K,) | episode가 terminate된 step에서 1 |
| `pert` | (K,) | perturbation pulse가 걸린 동안 1 (training에서 제외) |
| `info` | (12,) | 0 type (0 branch_stab, 1 branch_destab, 2 proper, 3 free, 4 random), 1 pair id, 5 branch time [s] |

## 6. 결과 요약

Best model (15 000 step), Python nominal model, 10 s, evaluation seed 20개 × start state 20개, mean ± 95 % CI:

| Controller | Reach | Stay | t_reach [s] | Max \|Δδ\| [°] | Filter |
|---|---|---|---|---|---|
| u = 0 | 0.28 ± 0.03 | 0.82 ± 0.08 | – | 29.0 ± 1.3 | – |
| Saturated LQR | 0.40 ± 0.03 | 0.82 ± 0.07 | – | 25.7 ± 1.4 | – |
| RL (best) | 1.00 | 0.975 ± 0.014 | 2.46 ± 0.13 | 13.4 ± 0.6 | 1.5 % |

한계: training seed 1개 (CI는 start state 선택에 대한 변동만 반영), PSS/E closed-loop 검증 전, Ω 안에서 bang-bang input.

## 7. 문제 해결

| Message | 원인과 해결 |
|---|---|
| `no episode files in ...dataset` | `dataset/`이 없거나 비어 있음. Script와 같은 폴더에 두거나 `DATASET_DIR` 수정 |
| `plant check failed` | `PLANT`와 `X_STAR_EXPECTED`가 맞지 않음 (5절) |
| `CUDA requested but torch.cuda.is_available() is False` | CPU용 PyTorch 또는 GPU 없음. CUDA build 설치 또는 `--cpu` |
| `step N: non-finite values ... -> restored step M` | NaN guard가 작동해 직전 정상 상태로 복구. 3번 넘으면 중단, 자세한 내용은 `nan_debug.txt` |
| `no checkpoint with a finite region score` | `--eval-only`에서 run 폴더에 `checkpoints/`나 `train_log.csv`가 없음. Best model 평가는 3.4 사용 |
