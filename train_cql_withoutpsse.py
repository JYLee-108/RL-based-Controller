# -*- coding: utf-8 -*-
"""
train_cql.py  --  Step 5 of the RL-Based Geometric Control project  [ADDED 2026-11-30]

Offline CQL-SAC on the PSS/E dataset (dataset/ep_*.npz) with a single structured
critic V that is also the Lyapunov function.

Decisions implemented (progress_log.md, section 9)
    D12/D13  V(e) = ||phi(e_bar) - phi(0)||^2 + eps ||e_n||^2, one network
    D55      structure B: Q is derived from V on each data transition
                 Q(x_k, u') = c(x_k, u') dt + gamma V(x_{k+1} + b (u' - u_k)),
                 b = (1 - exp(-dt/T1)) e_x1  (u enters only through x1)
    D56      gamma = 0.995 per control step, set as a horizon in seconds
    D57      CQL weight by Lagrange multiplier (target gap)
    D59/D60  reward penalty on V_ref violations kept as secondary shaping
    D60      CLF loss on V over the best admissible input + D53 margin loss at branch points;
             CLF weight by Lagrange multiplier (target mean violation)
    D61/D62  CLF loss on data states (structure B) and on nearby states sampled around them
             with the nominal model (continuous form), kept inside the data envelope
    D8       actor u = u*(grad V) + du,  u* = -u_max tanh(C_s dV/dx1 / (2 R_u u_max T1)),
             du = DU_MAX tanh(z), z ~ N(mu, sigma); u clipped to +-u_max

Evaluation (every EVAL_EVERY steps): closed loop in the Python model from validation-
episode states, with the CLF-QP safety filter on the learned V, compared with u = 0.

Usage (Python 3 with numpy and torch)
[REVISED 2026-12-03 g] self-contained: the plant is hard-coded in PLANT below (smib_model.py is not imported)
    python train_cql.py                 full run with the settings below
    python train_cql.py --steps 2000    short test
    python train_cql.py --cuda          force the GPU (--cpu forces the CPU)   [ADDED 2026-12-01 e]
Training runs on DEVICE; the closed-loop evaluation always runs on CPU copies of the networks
(one state per step is faster on the CPU).
Output in RUN_DIR: train_log.csv, report.txt, critic.pt, actor.pt, export.npz, settings.txt
"""
from __future__ import division, print_function

import os
import sys
import glob
import math
import time
import json
import copy                     # [ADDED 2026-12-01 f]

# ======================================================================
# USER SETTINGS -- edit here  (values marked [PROPOSED] are first guesses to be tuned)
# ======================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(HERE, 'dataset')
RUN_DIR = os.path.join(HERE, 'runs', 'run_001')
SEED = 0
# [REVISED 2026-12-01 e] 'auto' added (was 'cuda' / 'cpu'); command line --cuda or --cpu overrides this
DEVICE = 'auto'                 # 'auto' (CUDA if available), 'cuda' or 'cpu'

# ---- discount (D56) ----
HORIZON_S = 20.0 / 3.0          # s; gamma = 1 - dt / HORIZON_S = 0.995 at dt = 1/30 s

# ---- running cost ----
ALPHA = 0.1                     # Lyapunov decay rate (labels, CLF loss, filter)
W_UMAX_COST = 1.0               # W(u_max) = this x cost of a 1-scale state error -> R_u   [PROPOSED]
PENALTY = 'hinge'               # 'hinge' (D59) or 'barrier' (relaxed log barrier, proposed)
K_PEN = 10.0                    # beta: median violating penalty = K_PEN x median e'Qe       [PROPOSED]
BARRIER_T = 10.0                # barrier steepness t (slope outside = t)                     [PROPOSED]
BARRIER_MREF = 1.0              # margin beyond which the barrier gives no further reward     [PROPOSED]
V_MIN = 1e-6                    # V_ref below this: no penalty (state noise level)
NORMALIZE_COST = True           # divide the running cost by its dataset mean

# ---- networks ----
PHI_HIDDEN = (256, 256)
PHI_OUT = 64
EPS_V = 1e-3                    # eps in V
ACTOR_HIDDEN = (256, 256)
DU_MAX = 0.02                   # |du| bound around u* (pu machine base)                      [PROPOSED]

# ---- training ----
N_STEPS = 100000
BATCH = 512
LR_V = 3e-4
LR_PI = 3e-4
LR_LAGRANGE = 3e-3
TAU = 0.005                     # target-network Polyak factor
N_ACTION_GRID = 11              # actions in [-u_max, u_max] for CQL and the data CLF term
CQL_TARGET_GAP = 0.01           # constraint E[Q_data - softmin_u Q] <= gap (normalized units) [REVISED 2026-12-01 f] was 0.05
CQL_TEMP = 0.01                 # softmin temperature over the action grid                    [PROPOSED]
CLF_MARGIN = 1e-3               # relative margin in the CLF conditions
CLF_TOL = 1e-3                  # constraint: mean CLF violation <= CLF_TOL
CLF_V0 = 1e-3                   # added to V in the relative CLF conditions (near x*)
CLF_SAMPLE_SIGMA = 0.5          # nearby states: x + SIGMA * scale * N(0, 1)                 [PROPOSED]
N_CLF_SAMPLES = 256             # sampled states per step
D53_MARGIN = 1e-3
D53_WEIGHT = 1.0
ENTROPY_TARGET = math.log(2.0 * DU_MAX) - 1.0   # 1-D action on [-DU_MAX, DU_MAX] (uniform entropy - 1)
TEMP_INIT = 1e-3                # entropy temperature start (cost per step is ~dt in normalized units)
VAL_FRACTION = 0.1              # by episode, branch pairs kept together
USE_PULSE_TRANSITIONS = False   # transitions with the perturbation pulse active are disturbance-driven
                                # (P_ref/V_ref shifted), so the nominal-model Q and CLF terms do not hold

# ---- [ADDED 2026-12-01 f] safety of the training run ----
ACTOR_GRAD_CLIP = 10.0          # max gradient norm for the actor (critic already clipped at 10)
BEST_METRIC = 'final_err'       # best checkpoint: lowest closed-loop final |e_n| (RL + filter) at an evaluation
MAX_RESTORES = 3                # non-finite loss or weights: restore last good state; stop after this many

# ---- evaluation ----
EVAL_EVERY = 5000
N_EVAL_STARTS = 20              # closed-loop rollouts from validation states
EVAL_T = 10.0                   # s
FILTER_RHO = 1e4                # CLF-QP slack weight
# ======================================================================
# end of user settings
# ======================================================================

# ======================================================================
# [ADDED 2026-12-03 g] PLANT PARAMETERS -- hard-coded copy of the plant used for the dataset
# (900 MW, X_e 0.08, fast IEEET1: KA 400, TE 0.1, KF 0.01; D63/D64). train_cql.py no longer
# imports smib_model.py. If the plant is changed there, change the values here as well:
# the start-up check stops the run when x* does not satisfy f(x*) = 0 for these values.
# ======================================================================
PLANT = dict(
    sbase=100.0, mbase=1000.0, fbase=60.0,
    P_MW=900.0, Vt0=1.0475, Xe=0.08, Re=0.0, Vinf=1.0,
    # GENROU (machine base)
    Tdo=7.0, Tddo=0.05, Tqo=0.7, Tqqo=0.035, H=2.5, D=0.0,
    Xd=1.5, Xq=1.4, Xdp=0.12, Xqp=0.16, Xpp=0.08, Xl=0.06,
    # IEEET1 (quadratic saturation through (E1, SE1), (E2, SE2), PSS/E form)
    KA=400.0, TA=0.06, KE=-0.0074, TE=0.1, KF=0.01, TF=1.0,
    E1=3.1, SE1=0.33, E2=2.3, SE2=0.1, sat_form='quadratic',
    # TGOV1 (machine base)
    R=0.05, T1=1.0, T2=1.5, T3=0.75, Dt=0.1, W0=1.0,
    # control
    umax=0.1, delt=1.0 / 120.0, steps_per_ctrl=4,
)
# expected equilibrium for these values (checked at start-up)
X_STAR_EXPECTED = [1.399624, 1.0, 0.939386, 0.889231, 0.555399, -0.600189,
                   0.101434, 2.092958, 0.020930, 0.9, 0.9]
STATE_SCALE = [0.1, 0.005, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1, 0.01, 0.05, 0.05]   # per-state scale sigma_i
REF_LQR_Q_DIAG = [100.0, 10000.0, 0.1, 0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.1, 0.1]  # LQR for V_ref (D64)
REF_LQR_R = 1.0
# ======================================================================

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import torch.nn as nn                                 # noqa: E402

# [REVISED 2026-12-03 g] was: from smib_model import SMIBModel, IDX, N_STATES
STATE_NAMES = ['delta', 'w', 'Eqp', 'psi1d', 'Edp', 'psi2q', 'VR', 'Efd', 'xF', 'x1', 'x2']
N_STATES = 11
IDX = dict((name, i) for i, name in enumerate(STATE_NAMES))


class Plant(object):
    """[ADDED 2026-12-03 g] SMIB plant (GENROU + IEEET1 + TGOV1) from the hard-coded PLANT values.
    Same equations and attribute names as smib_model.SMIBModel (the parts train_cql.py uses):
    x_star, Vref, Pref, p, g, wb, f(), rk4_step(), error(), jacobian(), lqr_gain(), reference_lyapunov().
    Generator and network on the system base, governor and u on the machine base."""

    DEFAULT_SCALE = STATE_SCALE

    def __init__(self, params=None):
        p = dict(PLANT)
        p.update(params or {})
        self.p = p
        r = p['mbase'] / p['sbase']
        self.r = r
        self.wb = 2.0 * math.pi * p['fbase']
        self.H, self.D = p['H'] * r, p['D'] * r
        self.Xd, self.Xq = p['Xd'] / r, p['Xq'] / r
        self.Xdp, self.Xqp = p['Xdp'] / r, p['Xqp'] / r
        self.Xpp, self.Xl = p['Xpp'] / r, p['Xl'] / r
        self.a1 = (self.Xpp - self.Xl) / (self.Xdp - self.Xl)
        self.a2 = (self.Xdp - self.Xpp) / (self.Xdp - self.Xl)
        self.b1 = (self.Xpp - self.Xl) / (self.Xqp - self.Xl)
        self.b2 = (self.Xqp - self.Xpp) / (self.Xqp - self.Xl)
        q = math.sqrt(p['SE1'] * p['E1'] / (p['SE2'] * p['E2']))
        self.satA = (q * p['E2'] - p['E1']) / (q - 1.0)
        self.satB = p['SE1'] * p['E1'] / (p['E1'] - self.satA) ** 2
        self.g = np.zeros(N_STATES)
        self.g[IDX['x1']] = 1.0 / p['T1']
        self.P_lyap = None
        self.K_ref = None
        self._equilibrium()

    def sat(self, E):
        return 0.0 if E <= self.satA else self.satB * (E - self.satA) ** 2 / E

    def _network(self, x):
        d, Eqp, p1, Edp, p2 = x[0], x[2], x[3], x[4], x[5]
        psd = Eqp * self.a1 + p1 * self.a2
        psq = -Edp * self.b1 + p2 * self.b2
        Epp = complex(-psq, psd)
        Vinf = self.p['Vinf'] * complex(math.sin(d), math.cos(d))
        I = (Epp - Vinf) / complex(self.p['Re'], self.Xpp + self.p['Xe'])
        Vt = Vinf + complex(self.p['Re'], self.p['Xe']) * I
        return psd, psq, I.real, I.imag, abs(Vt)

    def f(self, x, u=0.0):
        p = self.p
        d, w, Eqp, p1, Edp, p2, VR, Efd, xF, x1, x2 = x
        psd, psq, idd, iq, Vt = self._network(x)
        Te = psd * iq - psq * idd
        dw = w - 1.0
        Pm = self.r * ((p['T2'] / p['T3']) * x1 + (1.0 - p['T2'] / p['T3']) * x2 - p['Dt'] * (w - p['W0']))
        VF = (p['KF'] / p['TF']) * Efd - xF
        dx = np.empty(N_STATES)
        dx[0] = self.wb * dw
        dx[1] = ((Pm - self.D * dw) / w - Te) / (2.0 * self.H)
        dx[2] = (Efd - Eqp - (self.Xd - self.Xdp) * (
            idd - (self.Xdp - self.Xpp) / (self.Xdp - self.Xl) ** 2
            * (p1 + (self.Xdp - self.Xl) * idd - Eqp))) / p['Tdo']
        dx[3] = (Eqp - p1 - (self.Xdp - self.Xl) * idd) / p['Tddo']
        dx[4] = (-Edp + (self.Xq - self.Xqp) * (
            iq - (self.Xqp - self.Xpp) / (self.Xqp - self.Xl) ** 2
            * (p2 + (self.Xqp - self.Xl) * iq + Edp))) / p['Tqo']
        dx[5] = (-Edp - p2 - (self.Xqp - self.Xl) * iq) / p['Tqqo']
        dx[6] = (p['KA'] * (self.Vref - Vt - VF) - VR) / p['TA']
        dx[7] = (VR - (p['KE'] + self.sat(Efd)) * Efd) / p['TE']
        dx[8] = ((p['KF'] / p['TF']) * Efd - xF) / p['TF']
        dx[9] = (self.Pref + u - (w - p['W0']) / p['R'] - x1) / p['T1']
        dx[10] = (x1 - x2) / p['T3']
        return dx

    def _equilibrium(self):
        p = self.p
        P = p['P_MW'] / p['sbase']
        th = math.asin(P * p['Xe'] / (p['Vt0'] * p['Vinf']))
        V = p['Vt0'] * complex(math.cos(th), math.sin(th))
        I = (V - p['Vinf']) / complex(0.0, p['Xe'])
        EQ = V + complex(0.0, self.Xq) * I
        dl = math.atan2(EQ.imag, EQ.real)
        rot = complex(math.cos(-(dl - math.pi / 2)), math.sin(-(dl - math.pi / 2)))
        Vdq, Idq = V * rot, I * rot
        vq, idd, iq = Vdq.imag, Idq.real, Idq.imag
        Eqp = vq + self.Xpp * idd + self.a2 * (self.Xdp - self.Xl) * idd
        psi1d = Eqp - (self.Xdp - self.Xl) * idd
        Edp = (self.Xq - self.Xqp) * iq
        psi2q = -Edp - (self.Xqp - self.Xl) * iq
        Efd = Eqp + (self.Xd - self.Xdp) * idd
        VR = (p['KE'] + self.sat(Efd)) * Efd
        xF = (p['KF'] / p['TF']) * Efd
        self.Pref = P / self.r
        self.Vref = p['Vt0'] + VR / p['KA']
        self.x_star = np.array([dl, 1.0, Eqp, psi1d, Edp, psi2q, VR, Efd, xF, self.Pref, self.Pref])

    def jacobian(self, x=None, u=0.0, eps=1e-7):
        x = self.x_star if x is None else x
        J = np.zeros((N_STATES, N_STATES))
        for k in range(N_STATES):
            e = np.zeros(N_STATES)
            e[k] = eps
            J[:, k] = (self.f(x + e, u) - self.f(x - e, u)) / (2.0 * eps)
        return J

    def rk4_step(self, x, u, h):
        k1 = self.f(x, u)
        k2 = self.f(x + 0.5 * h * k1, u)
        k3 = self.f(x + 0.5 * h * k2, u)
        k4 = self.f(x + h * k3, u)
        return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def error(self, x):
        e = np.array(x, dtype=float) - self.x_star
        e[0] = math.atan2(math.sin(e[0]), math.cos(e[0]))
        return e

    def lqr_gain(self):
        A = self.jacobian()
        n = N_STATES
        B = self.g.reshape(n, 1)
        Hm = np.vstack([np.hstack([A, -np.dot(B, B.T) / REF_LQR_R]),
                        np.hstack([-np.diag(REF_LQR_Q_DIAG), -A.T])])
        w, V = np.linalg.eig(Hm)
        Vs = V[:, w.real < 0]
        Pr = np.real(np.dot(Vs[n:, :], np.linalg.inv(Vs[:n, :])))
        return (np.dot(B.T, 0.5 * (Pr + Pr.T)) / REF_LQR_R).ravel()

    def reference_lyapunov(self, alpha=0.0):
        """(A_r + alpha I)^T P + P (A_r + alpha I) = -diag(1/scale^2); A_r = A - g K_LQR if A + alpha I is not Hurwitz."""
        A = self.jacobian()
        if np.max(np.linalg.eigvals(A).real) + alpha >= 0.0:
            self.K_ref = self.lqr_gain()
            A = A - np.outer(self.g, self.K_ref)
        A = A + alpha * np.eye(N_STATES)
        Q = np.diag(1.0 / np.asarray(self.DEFAULT_SCALE, dtype=float) ** 2)
        n = N_STATES
        M = np.kron(np.eye(n), A.T) + np.kron(A.T, np.eye(n))
        P = np.linalg.solve(M, -Q.reshape(-1, order='F')).reshape((n, n), order='F')
        P = 0.5 * (P + P.T)
        if np.min(np.linalg.eigvalsh(P)) <= 0.0:
            raise RuntimeError('reference P not positive definite')
        self.P_lyap = P
        return P

    def check(self):
        """Start-up check of the hard-coded values: f(x*) = 0 and x* = X_STAR_EXPECTED."""
        res = float(np.max(np.abs(self.f(self.x_star))))
        dev = float(np.max(np.abs(self.x_star - np.asarray(X_STAR_EXPECTED))))
        if res > 1e-8 or dev > 1e-5:
            raise RuntimeError('plant check failed: max|f(x*)| %.2e, deviation from X_STAR_EXPECTED %.2e; '
                               'PLANT values and X_STAR_EXPECTED do not belong together' % (res, dev))
        return res, dev


TYPE_NAMES = {0: 'branch_stab', 1: 'branch_destab', 2: 'proper', 3: 'free', 4: 'random'}


# ======================================================================
# model in torch (batched f(x, u)); checked against Plant.f (NumPy) at start  [REVISED 2026-12-03 g]
# ======================================================================
class TorchSMIB(object):
    def __init__(self, m, device):
        p = m.p
        if p['Re'] != 0.0:
            raise NotImplementedError('TorchSMIB assumes Re = 0')
        self.m = m
        self.dev = device
        self.c = dict(wb=m.wb, H=m.H, D=m.D, Xd=m.Xd, Xq=m.Xq, Xdp=m.Xdp, Xqp=m.Xqp, Xpp=m.Xpp,
                      Xl=m.Xl, a1=m.a1, a2=m.a2, b1=m.b1, b2=m.b2, r=m.r,
                      Xe=p['Xe'], Vinf=p['Vinf'], Tdo=p['Tdo'], Tddo=p['Tddo'], Tqo=p['Tqo'],
                      Tqqo=p['Tqqo'], KA=p['KA'], TA=p['TA'], KE=p['KE'], TE=p['TE'], KF=p['KF'],
                      TF=p['TF'], R=p['R'], T1=p['T1'], T2=p['T2'], T3=p['T3'], Dt=p['Dt'],
                      W0=p['W0'], satA=m.satA, satB=m.satB, Vref=m.Vref, Pref=m.Pref)
        self.sat_form = p['sat_form']

    def sat(self, E):
        c = self.c
        if self.sat_form == 'exponential':
            return c['satA'] * torch.exp(c['satB'] * E)
        d = torch.clamp(E - c['satA'], min=0.0)
        return c['satB'] * d * d / E

    def f(self, x, u):
        c = self.c
        d, w, Eqp, p1, Edp, p2, VR, Efd, xF, x1, x2 = [x[:, k] for k in range(N_STATES)]
        psd = Eqp * c['a1'] + p1 * c['a2']
        psq = -Edp * c['b1'] + p2 * c['b2']
        X = c['Xpp'] + c['Xe']
        a = -psq - c['Vinf'] * torch.sin(d)
        bb = psd - c['Vinf'] * torch.cos(d)
        idd = bb / X
        iq = -a / X
        vd = c['Vinf'] * torch.sin(d) - c['Xe'] * iq
        vq = c['Vinf'] * torch.cos(d) + c['Xe'] * idd
        Vt = torch.sqrt(vd * vd + vq * vq)
        Te = psd * iq - psq * idd
        dw = w - 1.0
        Pm = c['r'] * ((c['T2'] / c['T3']) * x1 + (1.0 - c['T2'] / c['T3']) * x2 - c['Dt'] * (w - c['W0']))
        VF = (c['KF'] / c['TF']) * Efd - xF
        out = [
            c['wb'] * dw,
            ((Pm - c['D'] * dw) / w - Te) / (2.0 * c['H']),
            (Efd - Eqp - (c['Xd'] - c['Xdp']) * (idd - (c['Xdp'] - c['Xpp']) / (c['Xdp'] - c['Xl']) ** 2
                                                 * (p1 + (c['Xdp'] - c['Xl']) * idd - Eqp))) / c['Tdo'],
            (Eqp - p1 - (c['Xdp'] - c['Xl']) * idd) / c['Tddo'],
            (-Edp + (c['Xq'] - c['Xqp']) * (iq - (c['Xqp'] - c['Xpp']) / (c['Xqp'] - c['Xl']) ** 2
                                            * (p2 + (c['Xqp'] - c['Xl']) * iq + Edp))) / c['Tqo'],
            (-Edp - p2 - (c['Xqp'] - c['Xl']) * iq) / c['Tqqo'],
            (c['KA'] * (c['Vref'] - Vt - VF) - VR) / c['TA'],
            (VR - (c['KE'] + self.sat(Efd)) * Efd) / c['TE'],
            ((c['KF'] / c['TF']) * Efd - xF) / c['TF'],
            (c['Pref'] + u - (w - c['W0']) / c['R'] - x1) / c['T1'],
            (x1 - x2) / c['T3'],
        ]
        return torch.stack(out, dim=1)


# ======================================================================
# networks
# ======================================================================
def mlp(n_in, hidden, n_out, act=nn.Softplus):
    layers, k = [], n_in
    for h in hidden:
        layers += [nn.Linear(k, h), act()]
        k = h
    layers.append(nn.Linear(k, n_out))
    return nn.Sequential(*layers)


class Features(object):
    """x (physical) -> e_bar normalized (12) and e_n normalized (11); angle wrapped."""

    def __init__(self, m, device):
        self.xs = torch.tensor(m.x_star, dtype=torch.float32, device=device)
        self.sc = torch.tensor(m.DEFAULT_SCALE, dtype=torch.float32, device=device)

    def __call__(self, x):
        e = x - self.xs
        dd = torch.atan2(torch.sin(e[:, 0]), torch.cos(e[:, 0]))
        s0 = self.sc[0]
        e_n = torch.cat([(dd / s0)[:, None], e[:, 1:] / self.sc[1:]], dim=1)
        ebar = torch.cat([(torch.sin(dd) / s0)[:, None],
                          ((1.0 - torch.cos(dd)) / (0.5 * s0 * s0))[:, None],
                          e[:, 1:] / self.sc[1:]], dim=1)
        return ebar, e_n


class Critic(nn.Module):
    """V(x) = ||phi(e_bar) - phi(0)||^2 + eps ||e_n||^2  (V(x*) = 0, V > 0 elsewhere)."""

    def __init__(self, feats):
        super(Critic, self).__init__()
        self.feats = feats
        self.phi = mlp(12, PHI_HIDDEN, PHI_OUT)

    def forward(self, x):
        ebar, e_n = self.feats(x)
        z = self.phi(ebar) - self.phi(torch.zeros(1, 12, device=x.device))
        return (z * z).sum(1) + EPS_V * (e_n * e_n).sum(1)


class Actor(nn.Module):
    """du = DU_MAX tanh(z), z ~ N(mu(x), sigma(x))."""

    def __init__(self, feats):
        super(Actor, self).__init__()
        self.feats = feats
        self.net = mlp(12, ACTOR_HIDDEN, 2, act=nn.ReLU)

    def forward(self, x, deterministic=False):
        ebar, _ = self.feats(x)
        o = self.net(ebar)
        mu, log_std = o[:, 0], torch.clamp(o[:, 1], -5.0, 1.0)
        std = torch.exp(log_std)
        z = mu if deterministic else mu + std * torch.randn_like(mu)
        t = torch.tanh(z)
        logp = (-0.5 * ((z - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
                - torch.log(DU_MAX * (1.0 - t * t) + 1e-6))
        return DU_MAX * t, logp


# ======================================================================
# data
# ======================================================================
def load_dataset(m):
    files = sorted(glob.glob(os.path.join(DATASET_DIR, 'ep_*.npz')))
    if not files:
        raise RuntimeError('no episode files in %s' % DATASET_DIR)
    eps = []
    for f in files:
        d = np.load(f)
        info = d['info']
        eps.append(dict(name=os.path.basename(f), x=d['x'], u=d['u'], done=d['done'], pert=d['pert'],
                        type=int(info[0]), pair=int(info[1]), t_branch=float(info[5])))
    return eps


def split_episodes(eps, rng):
    groups = {}
    for i, e in enumerate(eps):
        key = ('pair', e['pair']) if e['type'] in (0, 1) else ('ep', i)
        groups.setdefault(key, []).append(i)
    keys = sorted(groups.keys(), key=str)
    rng.shuffle(keys)
    n_val = max(1, int(round(VAL_FRACTION * len(keys))))
    val = set(i for k in keys[:n_val] for i in groups[k])
    return [i for i in range(len(eps)) if i not in val], sorted(val)


def transitions(eps, idx):
    X, U, XN, D, T, E = [], [], [], [], [], []
    for i in idx:
        e = eps[i]
        K = len(e['u'])
        keep = np.ones(K, dtype=bool) if USE_PULSE_TRANSITIONS else (e['pert'] == 0)
        X.append(e['x'][:K][keep])
        XN.append(e['x'][1:K + 1][keep])
        U.append(e['u'][keep])
        D.append(e['done'][keep])
        T.append(np.full(int(keep.sum()), e['type']))
        E.append(np.full(int(keep.sum()), i))
    return (np.concatenate(X), np.concatenate(U), np.concatenate(XN), np.concatenate(D).astype(float),
            np.concatenate(T), np.concatenate(E))


def branch_points(eps, idx, dt):
    """D53: (x_b, u_stab, xn_stab, u_destab, xn_destab) at the branch step of each pair in idx."""
    by_pair = {}
    for i in idx:
        e = eps[i]
        if e['type'] in (0, 1):
            by_pair.setdefault(e['pair'], {})[e['type']] = e
    out = []
    for pid, pr in sorted(by_pair.items()):
        if 0 not in pr or 1 not in pr:
            continue
        s, d = pr[0], pr[1]
        kb = int(round(s['t_branch'] / dt))
        if kb >= len(s['u']) or kb >= len(d['u']) or np.max(np.abs(s['x'][kb] - d['x'][kb])) > 1e-9:
            continue
        out.append((s['x'][kb], s['u'][kb], s['x'][kb + 1], d['u'][kb], d['x'][kb + 1]))
    return out


# ======================================================================
# cost
# ======================================================================
class Cost(object):
    """c(x_k, u) = e'Qe + W(u) + pen(Vdot_ref(x_k, u), V_ref(x_k)), divided by C_s.
    Vdot_ref is affine in u: Vdot(u) = Vdot0 + s (u), s = 2 e'P g."""

    def __init__(self, m, umax):
        self.umax = umax
        self.Ru = W_UMAX_COST / (2.0 * umax * umax * math.log(2.0))
        self.beta = 1.0
        self.Cs = 1.0

    def W(self, u):
        # [REVISED 2026-12-01 f] bound 1 - 1e-6 (was 1.0) keeps dW/du finite at the input limit
        s = torch.clamp(u / self.umax, -1.0 + 1e-6, 1.0 - 1e-6)
        # 2 R_u u_max int_0^u atanh(v/u_max) dv = 2 R_u u_max^2 * 0.5[(1+s)ln(1+s) + (1-s)ln(1-s)]
        g = torch.xlogy(1.0 + s, 1.0 + s) + torch.xlogy(1.0 - s, 1.0 - s)
        return self.Ru * self.umax * self.umax * g

    def psi(self, mm):
        t = BARRIER_T
        lin = -t * mm + 1.0 / t + (2.0 / t) * math.log(t)
        return torch.where(mm >= 1.0 / t ** 2, -torch.log(torch.clamp(mm, min=1.0 / t ** 2)) / t, lin)

    def pen_raw(self, Vdot, V):
        if PENALTY == 'hinge':
            return torch.clamp(Vdot + ALPHA * V, min=0.0)
        mm = -Vdot / torch.clamp(V, min=V_MIN) - ALPHA
        mref = torch.full_like(mm, BARRIER_MREF)
        p = self.psi(torch.minimum(mm, mref)) - self.psi(mref)
        return torch.where(V > V_MIN, p, torch.zeros_like(p))

    def __call__(self, eQe, Vr, Vd0, s, u):
        return (eQe + self.W(u) + self.beta * self.pen_raw(Vd0 + s * u, Vr)) / self.Cs


# ======================================================================
# CLF-QP filter and closed-loop evaluation (Python model)
# ======================================================================
def grad_V(critic, x_np, dev):
    x = torch.tensor(np.asarray(x_np)[None, :], dtype=torch.float32, device=dev, requires_grad=True)
    V = critic(x)
    g, = torch.autograd.grad(V.sum(), x)
    return float(V.item()), g[0].cpu().numpy().astype(float)


def policy_u(critic, actor, cost, m, x_np, dev, deterministic=True):
    V, gV = grad_V(critic, x_np, dev)
    ustar = -m.p['umax'] * math.tanh(cost.Cs * gV[IDX['x1']] / (2.0 * cost.Ru * m.p['umax'] * m.p['T1']))
    with torch.no_grad():
        du, _ = actor(torch.tensor(np.asarray(x_np)[None, :], dtype=torch.float32, device=dev), deterministic)
    return max(-m.p['umax'], min(m.p['umax'], ustar + float(du.item()))), V, gV


def clf_filter(m, x, u_rl, V, gV):
    """min (u - u_rl)^2 + rho s^2  s.t.  gV'(f + g u) <= -alpha V + s, |u| <= u_max, s >= 0."""
    umax = m.p['umax']
    a = float(np.dot(gV, m.f(x, 0.0)))
    bg = float(np.dot(gV, m.g))
    h = a + bg * u_rl + ALPHA * V
    if h <= 0.0:
        return u_rl, 0.0
    lam = h / (bg * bg + 1.0 / FILTER_RHO)
    u = max(-umax, min(umax, u_rl - lam * bg))
    return u, max(0.0, a + bg * u + ALPHA * V)


def rollout(m, x0, ctrl, T, dt, h):
    """ctrl(x) -> (u, s). Zero-order hold over dt, RK4 with step h."""
    x = np.array(x0, dtype=float)
    n = int(round(T / dt))
    sub = int(round(dt / h))
    maxd, nfilt, smax = 0.0, 0, 0.0
    for _ in range(n):
        u, s = ctrl(x)
        nfilt += s > 0.0
        smax = max(smax, s)
        for _ in range(sub):
            x = m.rk4_step(x, u, h)
        maxd = max(maxd, abs(math.degrees(m.error(x)[0])))
    en = m.error(x) / np.asarray(m.DEFAULT_SCALE)
    return maxd, float(np.linalg.norm(en)), nfilt / float(n), smax


def evaluate(m, critic, actor, cost, starts, dev):
    dt = m.p['delt'] * m.p['steps_per_ctrl']
    h = m.p['delt'] / 2.0
    res = {'rl': [], 'zero': []}
    for x0 in starts:
        def c_rl(x):
            u, V, gV = policy_u(critic, actor, cost, m, x, dev)
            return clf_filter(m, x, u, V, gV)
        res['rl'].append(rollout(m, x0, c_rl, EVAL_T, dt, h))
        res['zero'].append(rollout(m, x0, lambda x: (0.0, 0.0), EVAL_T, dt, h))
    out = {}
    for k, v in res.items():
        a = np.array(v)
        out[k] = dict(max_angle=float(a[:, 0].max()), final_err=float(a[:, 1].mean()),
                      filt_frac=float(a[:, 2].mean()), s_max=float(a[:, 3].max()))
    return out


# ======================================================================
# main
# ======================================================================
def main():
    n_steps = N_STEPS
    if '--steps' in sys.argv:
        n_steps = int(sys.argv[sys.argv.index('--steps') + 1])
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)
    # [REVISED 2026-12-01 e] device selection (was dev = torch.device(DEVICE))
    dev_name = 'cuda' if '--cuda' in sys.argv else 'cpu' if '--cpu' in sys.argv else DEVICE
    if dev_name == 'auto':
        dev_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False '
                           '(install a CUDA build of torch or run with --cpu)')
    dev = torch.device(dev_name)
    dev_info = ('cuda: %s' % torch.cuda.get_device_name(0)) if dev_name == 'cuda' else 'cpu'
    if dev_name == 'cuda':
        torch.cuda.manual_seed_all(SEED)
    print('training device: %s' % dev_info)
    cpu = torch.device('cpu')
    if not os.path.isdir(RUN_DIR):
        os.makedirs(RUN_DIR)
    t0 = time.time()

    m = Plant()                                     # [REVISED 2026-12-03 g] was SMIBModel()
    plant_res, plant_dev = m.check()
    P = m.reference_lyapunov(alpha=ALPHA)
    dt = m.p['delt'] * m.p['steps_per_ctrl']
    gamma = 1.0 - dt / HORIZON_S
    umax = m.p['umax']
    tm = TorchSMIB(m, dev)
    feats = Features(m, dev)

    # ---- torch model check ----
    xt = m.x_star + 0.05 * rng.randn(64, N_STATES) * np.asarray(m.DEFAULT_SCALE)
    ut = rng.uniform(-umax, umax, 64)
    f_np = np.array([m.f(xx, uu) for xx, uu in zip(xt, ut)])
    with torch.no_grad():
        f_t = tm.f(torch.tensor(xt, dtype=torch.float64), torch.tensor(ut, dtype=torch.float64)).numpy()
    f_err = float(np.max(np.abs(f_np - f_t)) / (np.max(np.abs(f_np)) + 1e-12))
    if f_err > 1e-9:
        raise RuntimeError('torch f differs from Plant.f (rel %.2e)' % f_err)   # [REVISED 2026-12-03 g]

    # ---- data ----
    eps = load_dataset(m)
    tr_idx, va_idx = split_episodes(eps, rng)
    X, U, XN, DN, TY, EP = transitions(eps, tr_idx)
    Xv, Uv, XNv, DNv, TYv, EPv = transitions(eps, va_idx)
    bps = branch_points(eps, tr_idx, dt)

    sc = np.asarray(m.DEFAULT_SCALE)
    Qd = 1.0 / sc ** 2

    def ref_quantities(Xa, Ua):
        E = Xa - m.x_star
        E[:, 0] = np.arctan2(np.sin(E[:, 0]), np.cos(E[:, 0]))
        eQe = (E * E * Qd).sum(1)
        Vr = np.einsum('ij,jk,ik->i', E, P, E)
        with torch.no_grad():
            F0 = tm.f(torch.tensor(Xa, dtype=torch.float64), torch.zeros(len(Xa), dtype=torch.float64)).numpy()
        Vd0 = 2.0 * np.einsum('ij,jk,ik->i', E, P, F0)
        s = 2.0 * E.dot(P).dot(m.g)
        return eQe, Vr, Vd0, s

    eQe, Vr, Vd0, S = ref_quantities(X, U)
    eQev, Vrv, Vd0v, Sv = ref_quantities(Xv, Uv)

    # data envelope (D61)
    all_x = np.concatenate([e['x'] for e in eps])
    E_all = all_x - m.x_star
    E_all[:, 0] = np.arctan2(np.sin(E_all[:, 0]), np.cos(E_all[:, 0]))
    Vr_all = np.einsum('ij,jk,ik->i', E_all, P, E_all)
    env = dict(max_angle_deg=float(np.degrees(np.abs(E_all[:, 0]).max())),
               max_speed=float(np.abs(E_all[:, 1]).max()), max_Vref=float(Vr_all.max()))

    # ---- cost scaling: beta and C_s from the data ----
    cost = Cost(m, umax)
    tt = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    with torch.no_grad():
        raw = cost.pen_raw(tt(Vd0 + S * U), tt(Vr)).cpu().numpy()
    viol = raw > 0
    if viol.any():
        cost.beta = K_PEN * float(np.median(eQe)) / float(np.median(raw[viol]))
    with torch.no_grad():
        c_data = cost(tt(eQe), tt(Vr), tt(Vd0), tt(S), tt(U)).cpu().numpy()
    if NORMALIZE_COST:
        cost.Cs = float(np.mean(c_data))
    b_vec = np.zeros(N_STATES)
    b_vec[IDX['x1']] = 1.0 - math.exp(-dt / m.p['T1'])

    # tensors
    Xt, Ut, XNt, DNt = tt(X), tt(U), tt(XN), tt(DN)
    eQet, Vrt, Vd0t, St = tt(eQe), tt(Vr), tt(Vd0), tt(S)
    bt = tt(b_vec)
    gt = tt(m.g)
    ugrid = torch.linspace(-umax, umax, N_ACTION_GRID, device=dev)
    BPx = tt(np.array([b[0] for b in bps])) if bps else None
    BPus, BPxs = (tt(np.array([b[1] for b in bps])), tt(np.array([b[2] for b in bps]))) if bps else (None, None)
    BPud, BPxd = (tt(np.array([b[3] for b in bps])), tt(np.array([b[4] for b in bps]))) if bps else (None, None)
    if bps:
        bq = ref_quantities(np.array([b[0] for b in bps]), np.array([b[1] for b in bps]))
        BPq = [tt(a) for a in bq]
    Pt = tt(P)
    xst = tt(m.x_star)
    sct = tt(sc)
    vref_max = env['max_Vref']

    critic, actor = Critic(feats).to(dev), Actor(feats).to(dev)
    critic_t = Critic(feats).to(dev)
    critic_t.load_state_dict(critic.state_dict())
    for p_ in critic_t.parameters():
        p_.requires_grad_(False)
    opt_v = torch.optim.Adam(critic.parameters(), lr=LR_V)
    opt_pi = torch.optim.Adam(actor.parameters(), lr=LR_PI)
    log_temp = torch.full((1,), math.log(TEMP_INIT), device=dev, requires_grad=True)
    log_lcql = torch.zeros(1, device=dev, requires_grad=True)
    log_lclf = torch.zeros(1, device=dev, requires_grad=True)
    opt_l = torch.optim.Adam([log_temp, log_lcql, log_lclf], lr=LR_LAGRANGE)
    decay = math.exp(-ALPHA * dt)

    # ---------- [ADDED 2026-12-01 f] last-good snapshots, best checkpoint, non-finite guard ----------
    def snapshot(at_step):
        return dict(step=at_step, critic=copy.deepcopy(critic.state_dict()),
                    critic_t=copy.deepcopy(critic_t.state_dict()), actor=copy.deepcopy(actor.state_dict()),
                    opt_v=copy.deepcopy(opt_v.state_dict()), opt_pi=copy.deepcopy(opt_pi.state_dict()),
                    opt_l=copy.deepcopy(opt_l.state_dict()),
                    lam=[t_.detach().clone() for t_ in (log_temp, log_lcql, log_lclf)])

    def restore(sn):
        critic.load_state_dict(sn['critic'])
        critic_t.load_state_dict(sn['critic_t'])
        actor.load_state_dict(sn['actor'])
        opt_v.load_state_dict(sn['opt_v'])
        opt_pi.load_state_dict(sn['opt_pi'])
        opt_l.load_state_dict(sn['opt_l'])
        with torch.no_grad():
            for t_, v_ in zip((log_temp, log_lcql, log_lclf), sn['lam']):
                t_.copy_(v_)

    def weights_finite():
        return all(bool(torch.isfinite(p_).all()) for net in (critic, actor) for p_ in net.parameters())

    def save_cpu(net, name):
        torch.save({k_: v_.detach().cpu() for k_, v_ in net.state_dict().items()}, os.path.join(RUN_DIR, name))

    debug_path = os.path.join(RUN_DIR, 'nan_debug.txt')
    last_good = snapshot(0)
    best = dict(value=float('inf'), step=0, row=None)
    n_restores = 0

    def Q_of(Vnet, xk, xn, uk, u, q):
        """Q(x_k, u) = c(x_k, u) dt + gamma V(x_{k+1} + b (u - u_k)); u shape (B,) or (B, G)."""
        if u.dim() == 1:
            xs = xn + bt[None, :] * (u - uk)[:, None]
            return cost(q[0], q[1], q[2], q[3], u) * dt + gamma * Vnet(xs)
        B, G = u.shape
        xs = xn[:, None, :] + bt[None, None, :] * (u - uk[:, None])[:, :, None]
        Vs = Vnet(xs.reshape(B * G, N_STATES)).reshape(B, G)
        cq = cost(q[0][:, None], q[1][:, None], q[2][:, None], q[3][:, None], u)
        return cq * dt + gamma * Vs, Vs

    def cpu_copies():
        """[ADDED 2026-12-01 e] CPU copies of critic and actor for the closed-loop evaluation."""
        fc = Features(m, cpu)
        c_, a_ = Critic(fc), Actor(fc)
        c_.load_state_dict({k_: v_.detach().cpu() for k_, v_ in critic.state_dict().items()})
        a_.load_state_dict({k_: v_.detach().cpu() for k_, v_ in actor.state_dict().items()})
        return c_.eval(), a_.eval()

    def ustar_of(xk):
        """HJB input from the current critic (no gradient to the critic or actor)."""
        with torch.enable_grad():
            xg = xk.detach().clone().requires_grad_(True)
            g, = torch.autograd.grad(critic(xg).sum(), xg)
        g = g.detach()
        return -umax * torch.tanh(cost.Cs * g[:, IDX['x1']] / (2.0 * cost.Ru * umax * m.p['T1']))

    def sample_nearby(B):
        j = torch.randint(0, Xt.shape[0], (B * 2,), device=dev)
        xs = Xt[j] + CLF_SAMPLE_SIGMA * sct[None, :] * torch.randn(B * 2, N_STATES, device=dev)
        e = xs - xst
        e = torch.cat([torch.atan2(torch.sin(e[:, :1]), torch.cos(e[:, :1])), e[:, 1:]], 1)
        vr = ((e @ Pt) * e).sum(1)
        keep = vr <= vref_max
        return xs[keep][:B]

    # validation starts for closed-loop evaluation: half random validation states, half from the
    # 10 % of validation states with the largest V_ref (recovery from large excursions, D61)
    n_h = N_EVAL_STARTS // 2
    top = np.argsort(Vrv)[-max(n_h, len(Vrv) // 10):]
    starts = np.concatenate([Xv[rng.choice(len(Xv), size=N_EVAL_STARTS - n_h, replace=False)],
                             Xv[rng.choice(top, size=n_h, replace=False)]])

    log_path = os.path.join(RUN_DIR, 'train_log.csv')
    flog = open(log_path, 'w')
    cols = ['step', 'L_bell', 'cql_gap', 'clf_data', 'clf_samp', 'd53', 'lam_cql', 'lam_clf', 'temp',
            'pi_loss', 'val_bell', 'val_clf', 'ev_max_angle', 'ev_final_err', 'ev_filt_frac', 'ev_s_max',
            'zero_max_angle', 'zero_final_err', 'elapsed_s']
    flog.write(','.join(cols) + '\n')

    # [REVISED 2026-12-01 e] validation tensors kept on the device (were rebuilt at every check)
    Xvt, XNvt, Uvt = tt(Xv), tt(XNv), tt(Uv)
    qv = [tt(eQev), tt(Vrv), tt(Vd0v), tt(Sv)]

    def val_metrics():
        with torch.no_grad():
            j = torch.randint(0, len(Xv), (4096,), device=dev)
            xk, xn, uk = Xvt[j], XNvt[j], Uvt[j]
            q = [a[j] for a in qv]
            y = Q_of(critic_t, xk, xn, uk, uk, q)
            vb = float(((critic(xk) - y) ** 2).mean())
            G = ugrid.shape[0]
            xs = xn[:, None, :] + bt[None, None, :] * (ugrid[None, :] - uk[:, None])[:, :, None]
            Vs = critic(xs.reshape(-1, N_STATES)).reshape(len(j), G)
            Vk = critic(xk)
            vc = float((Vs.min(1)[0] / (Vk + CLF_V0) - decay + CLF_MARGIN > 0).float().mean())
        return vb, vc

    stats = {}
    last = None                                     # [ADDED 2026-12-01 f]
    for step in range(1, n_steps + 1):
        j = torch.randint(0, Xt.shape[0], (BATCH,), device=dev)
        xk, uk, xn, dn = Xt[j], Ut[j], XNt[j], DNt[j]
        q = [eQet[j], Vrt[j], Vd0t[j], St[j]]
        temp = log_temp.exp().detach()
        lcql = log_lcql.exp().detach()
        lclf = log_lclf.exp().detach()

        # ---------- critic ----------
        us = ustar_of(xk)
        with torch.no_grad():
            du, logp = actor(xk)
            upi = torch.clamp(us + du, -umax, umax)
            y = (cost(q[0], q[1], q[2], q[3], upi) * dt
                 + gamma * (1.0 - dn) * critic_t(xn + bt[None, :] * (upi - uk)[:, None])
                 + temp * logp)
        Vk = critic(xk)
        L_bell = ((Vk - y) ** 2).mean()

        Ug = ugrid[None, :].expand(BATCH, -1)
        Qg, Vs = Q_of(critic, xk, xn, uk, Ug, q)
        Qd_ = Q_of(critic, xk, xn, uk, uk, q)
        softmin = -CQL_TEMP * (torch.logsumexp(-Qg / CQL_TEMP, dim=1) - math.log(Qg.shape[1]))
        cql_gap = (Qd_ - softmin).mean()

        clf_d = torch.relu(Vs.min(1)[0] / (Vk + CLF_V0) - decay + CLF_MARGIN)

        xsn = sample_nearby(N_CLF_SAMPLES).detach().requires_grad_(True)
        Vsn = critic(xsn)
        gsn, = torch.autograd.grad(Vsn.sum(), xsn, create_graph=True)
        fx = tm.f(xsn, torch.zeros(xsn.shape[0], device=dev))
        lhs = (gsn * fx).sum(1) + ALPHA * Vsn - umax * torch.abs(gsn @ gt)
        clf_s = torch.relu(lhs / (Vsn + CLF_V0) + CLF_MARGIN)
        clf_mean = torch.cat([clf_d, clf_s]).mean()

        if bps:
            Qs = cost(BPq[0], BPq[1], BPq[2], BPq[3], BPus) * dt + gamma * critic(BPxs)
            Qdd = cost(BPq[0], BPq[1], BPq[2], BPq[3], BPud) * dt + gamma * critic(BPxd)
            with torch.no_grad():
                vio_d = (BPq[2] + BPq[3] * BPud + ALPHA * BPq[1]) > 0
                vio_s = (BPq[2] + BPq[3] * BPus + ALPHA * BPq[1]) > 0
                msk = (vio_d & ~vio_s).float()
            d53 = (torch.relu(Qs - Qdd + D53_MARGIN) * msk).sum() / torch.clamp(msk.sum(), min=1.0)
        else:
            d53 = torch.zeros((), device=dev)

        loss_v = (L_bell + lcql * (cql_gap - CQL_TARGET_GAP) + lclf * (clf_mean - CLF_TOL)
                  + D53_WEIGHT * d53)

        # [ADDED 2026-12-01 f] non-finite guard (critic terms)
        terms = dict(L_bell=L_bell, cql_gap=cql_gap, clf_data=clf_d.mean(), clf_samp=clf_s.mean(), d53=d53,
                     V_k_max=Vk.max(), target_y_max=y.abs().max(), Qgrid_max=Qg.abs().max(),
                     V_samples_max=Vsn.max(), gradV_samples_max=gsn.abs().max(), logp_min=logp.min())
        bad = [k_ for k_, v_ in terms.items() if not bool(torch.isfinite(v_).all())]
        if bad or not weights_finite():
            n_restores += 1
            with open(debug_path, 'a') as fh:
                fh.write('step %d: non-finite %s; weights finite: %s; restoring state of step %d (restore %d of %d)\n'
                         % (step, ', '.join(bad) if bad else '(none in losses)', weights_finite(),
                            last_good['step'], n_restores, MAX_RESTORES))
                fh.write('  values: %s\n' % ', '.join('%s %.4g' % (k_, float(v_.detach().max()))
                                                     for k_, v_ in terms.items()))
            print('step %d: non-finite values (%s) -> restored step %d' % (step, ', '.join(bad) or 'weights',
                                                                          last_good['step']))
            restore(last_good)
            opt_v.zero_grad()
            opt_pi.zero_grad()
            opt_l.zero_grad()
            if n_restores > MAX_RESTORES:
                print('stopped: %d restores' % n_restores)
                break
            continue

        opt_v.zero_grad()
        loss_v.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt_v.step()

        # ---------- actor ----------
        us = ustar_of(xk)
        du, logp = actor(xk)
        upi = torch.clamp(us + du, -umax, umax)
        Qpi = cost(q[0], q[1], q[2], q[3], upi) * dt + gamma * critic(xn + bt[None, :] * (upi - uk)[:, None])
        pi_loss = (Qpi + temp * logp).mean()
        opt_pi.zero_grad()
        pi_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), ACTOR_GRAD_CLIP)   # [ADDED 2026-12-01 f]
        opt_pi.step()
        critic.zero_grad()

        # ---------- temperature and Lagrange multipliers ----------
        l_loss = (-(log_temp * (logp.detach() + ENTROPY_TARGET).mean())
                  - log_lcql * (cql_gap.detach() - CQL_TARGET_GAP)
                  - log_lclf * (clf_mean.detach() - CLF_TOL))
        opt_l.zero_grad()
        l_loss.backward()
        opt_l.step()
        with torch.no_grad():
            log_lcql.clamp_(-10.0, 10.0)
            log_lclf.clamp_(-10.0, 10.0)
            log_temp.clamp_(-12.0, 2.0)

        # ---------- target ----------
        with torch.no_grad():
            for pt_, p_ in zip(critic_t.parameters(), critic.parameters()):
                pt_.mul_(1.0 - TAU).add_(TAU * p_)

        for k_, v_ in (('L_bell', L_bell), ('cql_gap', cql_gap), ('clf_data', clf_d.mean()),
                       ('clf_samp', clf_s.mean()), ('d53', d53), ('pi_loss', pi_loss)):
            stats.setdefault(k_, []).append(float(v_.detach()))

        if step % EVAL_EVERY == 0 or step == n_steps:
            vb, vc = val_metrics()
            c_cpu, a_cpu = cpu_copies()                      # [REVISED 2026-12-01 e] was evaluate(..., dev)
            ev = evaluate(m, c_cpu, a_cpu, cost, starts, cpu)
            row = [step] + [np.mean(stats[k_]) for k_ in ('L_bell', 'cql_gap', 'clf_data', 'clf_samp', 'd53')]
            # [REVISED 2026-12-01] .item() instead of float() on tensors that require grad (removes the UserWarning)
            row += [log_lcql.exp().item(), log_lclf.exp().item(), log_temp.exp().item(), np.mean(stats['pi_loss'])]
            row += [vb, vc, ev['rl']['max_angle'], ev['rl']['final_err'], ev['rl']['filt_frac'], ev['rl']['s_max'],
                    ev['zero']['max_angle'], ev['zero']['final_err'], time.time() - t0]
            flog.write(','.join('%.6g' % v for v in row) + '\n')
            flog.flush()
            print('step %d  bell %.3e  cql %.3e  clf %.3e/%.3e  d53 %.2e  lam %.3g/%.3g  T %.2e  '
                  'val_clf %.3f  eval: max angle %.2f deg (u=0 %.2f), final err %.3f (u=0 %.3f), filter %.3f'
                  % (step, row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], vc,
                     ev['rl']['max_angle'], ev['zero']['max_angle'], ev['rl']['final_err'],
                     ev['zero']['final_err'], ev['rl']['filt_frac']))
            stats = {}
            last = (row, ev, vb, vc)
            # [ADDED 2026-12-01 f] last good state and best checkpoint
            if all(np.isfinite(v_) for v_ in row) and weights_finite():
                last_good = snapshot(step)
                metric = ev['rl'][BEST_METRIC]
                if metric < best['value']:
                    best = dict(value=metric, step=step, row=row, ev=ev)
                    save_cpu(critic, 'critic_best.pt')
                    save_cpu(actor, 'actor_best.pt')
                    with open(os.path.join(RUN_DIR, 'best.txt'), 'w') as fh:
                        fh.write('best checkpoint: step %d, %s %.6g (RL + filter), max angle %.3f deg, filter %.4f, '
                                 's max %.4g; u = 0: final |e_n| %.6g, max angle %.3f deg\n'
                                 % (step, BEST_METRIC, metric, ev['rl']['max_angle'], ev['rl']['filt_frac'],
                                    ev['rl']['s_max'], ev['zero']['final_err'], ev['zero']['max_angle']))
                    print('  new best checkpoint at step %d (%s %.4g)' % (step, BEST_METRIC, metric))
    flog.close()

    # ---------- save ----------
    # [REVISED 2026-12-01 e] saved as CPU tensors so they load without a GPU
    torch.save({k_: v_.detach().cpu() for k_, v_ in critic.state_dict().items()}, os.path.join(RUN_DIR, 'critic.pt'))
    torch.save({k_: v_.detach().cpu() for k_, v_ in actor.state_dict().items()}, os.path.join(RUN_DIR, 'actor.pt'))
    exp = {}
    for name, net in (('phi', critic.phi), ('actor', actor.net)):
        for k_, v_ in net.state_dict().items():
            exp['%s.%s' % (name, k_)] = v_.cpu().numpy()
    exp.update(x_star=m.x_star, scale=sc, eps_v=EPS_V, du_max=DU_MAX, umax=umax, Ru=cost.Ru, Cs=cost.Cs,
               alpha=ALPHA, gamma=gamma, dt=dt)
    np.savez(os.path.join(RUN_DIR, 'export.npz'), **exp)

    settings = dict((k_, v_) for k_, v_ in globals().items() if k_.isupper() and isinstance(v_, (int, float, str, tuple)))
    settings['DEVICE_USED'] = dev_info                  # [ADDED 2026-12-01 e]
    with open(os.path.join(RUN_DIR, 'settings.txt'), 'w') as fh:
        fh.write(json.dumps(settings, indent=1, sort_keys=True, default=str))

    if last is None:                                # [ADDED 2026-12-01 f] stopped before the first evaluation
        print('no evaluation completed; nothing to report')
        return
    row, ev, vb, vc = last
    rep = ['train_cql.py report', '',
           'episodes: %d (train %d, val %d), transitions: train %d, val %d, branch points (D53): %d'
           % (len(eps), len(tr_idx), len(va_idx), len(X), len(Xv), len(bps)),
           'pulse-active transitions %s' % ('used' if USE_PULSE_TRANSITIONS else 'excluded'),
           'training device: %s (evaluation on cpu)' % dev_info,      # [ADDED 2026-12-01 e]
           'torch f check: max relative difference %.2e' % f_err,
           'plant (hard-coded, [ADDED 2026-12-03 g]): max |f(x*)| %.2e, x* deviation from X_STAR_EXPECTED %.2e'
           % (plant_res, plant_dev),
           'data envelope (D61): max angle dev %.3f deg, max speed dev %.4e, max V_ref %.4g'
           % (env['max_angle_deg'], env['max_speed'], env['max_Vref']),
           'gamma %.5f (horizon %.3f s), dt %.5f s, R_u %.4g, beta %.4g (%s), C_s %.4g'
           % (gamma, HORIZON_S, dt, cost.Ru, cost.beta, PENALTY, cost.Cs),
           'steps %d, time %.1f s' % (n_steps, time.time() - t0),
           'restores after non-finite values: %d (see nan_debug.txt)' % n_restores,          # [ADDED 2026-12-01 f]
           ('best checkpoint (critic_best.pt, actor_best.pt): step %d, closed-loop %s %.4g'
            % (best['step'], BEST_METRIC, best['value'])) if best['row'] is not None
           else 'best checkpoint: none (no finite evaluation)', '',
           'final (last %d steps): L_bell %.3e, cql_gap %.3e, clf_data %.3e, clf_samp %.3e, d53 %.3e'
           % (min(EVAL_EVERY, n_steps), row[1], row[2], row[3], row[4], row[5]),
           'lambda_cql %.4g, lambda_clf %.4g, temperature %.3e' % (row[6], row[7], row[8]),
           'validation: Bellman MSE %.3e, CLF violation fraction (data states) %.4f' % (vb, vc), '',
           'closed loop, Python model, %d validation starts, %.0f s:' % (len(starts), EVAL_T),
           '  %-22s %12s %16s %14s %10s' % ('', 'max angle', 'final |e_n| avg', 'filter active', 's max'),
           '  %-22s %12.3f %16.4f %14.4f %10.3e' % ('RL + CLF-QP filter', ev['rl']['max_angle'],
                                                   ev['rl']['final_err'], ev['rl']['filt_frac'], ev['rl']['s_max']),
           '  %-22s %12.3f %16.4f %14s %10s' % ('u = 0', ev['zero']['max_angle'], ev['zero']['final_err'], '-', '-')]
    text = '\n'.join(rep)
    with open(os.path.join(RUN_DIR, 'report.txt'), 'w') as fh:
        fh.write(text + '\n')
    print(text)


if __name__ == '__main__':
    # [REVISED 2026-12-01 e] --cuda / --cpu now handled inside main() (DEVICE = 'auto' otherwise)
    main()
    print('working')
