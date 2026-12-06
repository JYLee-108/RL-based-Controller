from __future__ import division, print_function

import os
import sys
import glob
import math
import time
import json
import copy

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(HERE, 'dataset')
RUN_DIR = os.path.join(HERE, 'runs', 'run_nstep_001')
SEED = 0
DEVICE = 'auto'

HORIZON_S = 20.0 / 3.0

ALPHA = 0.1
W_UMAX_COST = 1.0
K_PEN = 10.0
PHI_HIDDEN = (256, 256)
PHI_OUT = 64
EPS_V = 1e-3
ACTOR_HIDDEN = (256, 256)
DU_MAX = 0.02

N_STEPS = 15000
BATCH = 512
LR_V = 3e-4
LR_PI = 3e-4
LR_LAGRANGE = 3e-3
TAU = 0.005
N_ACTION_GRID = 11
CQL_TARGET_GAP = 0.01
CQL_TEMP = 0.01
D53_MARGIN = 1e-3
D53_WEIGHT = 1.0
ENTROPY_TARGET = math.log(2.0 * DU_MAX) - 1.0
TEMP_INIT = 1e-3
VAL_FRACTION = 0.1
DEC_MU = 5e-5
SHELL_R_MIN = 1e-3
SHELL_R_MAX = 30.0
NSTEP_N = 15
OMEGA_ANGLE_DEG = 1.0
OMEGA_SPEED = 2.5e-4
N_ROLL_OUT = 128
N_ROLL_IN = 64
ROLL_SUBSTEPS = 2
NSTEP_EVERY = 4
NSTEP_TOL = 1e-3
STAY_TOL = 1e-3
CERT_NSTEP_EVAL = 2000
CERT_NSTEP_FINAL = 20000

ACTOR_GRAD_CLIP = 10.0
BEST_ERR_MAX = 0.01
BEST_WEIGHTS = dict(no_reach=1.0, leave=1.0, traj_nviol=1.0, samp_nviol=1.0, filt=1.0)
MAX_RESTORES = 3

EVAL_EVERY = 5000
N_EVAL_STARTS = 20
EVAL_T = 10.0
FILTER_RHO = 1e4

N_EVAL_SEEDS = 20
N_EVAL_SEEDS_CKPT = 10
EVAL_SEED_BASE = 1000
N_EVAL_WORKERS = 1
CHATTER_T = 3.0

PLANT = dict(
    sbase=100.0, mbase=1000.0, fbase=60.0,
    P_MW=900.0, Vt0=1.0475, Xe=0.08, Re=0.0, Vinf=1.0,
    Tdo=7.0, Tddo=0.05, Tqo=0.7, Tqqo=0.035, H=2.5, D=0.0,
    Xd=1.5, Xq=1.4, Xdp=0.12, Xqp=0.16, Xpp=0.08, Xl=0.06,
    KA=400.0, TA=0.06, KE=-0.0074, TE=0.1, KF=0.01, TF=1.0,
    E1=3.1, SE1=0.33, E2=2.3, SE2=0.1,
    R=0.05, T1=1.0, T2=1.5, T3=0.75, Dt=0.1, W0=1.0,
    umax=0.1, delt=1.0 / 120.0, steps_per_ctrl=4,
)
X_STAR_EXPECTED = [1.399624, 1.0, 0.939386, 0.889231, 0.555399, -0.600189,
                   0.101434, 2.092958, 0.020930, 0.9, 0.9]
STATE_SCALE = [0.1, 0.005, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1, 0.01, 0.05, 0.05]
REF_LQR_Q_DIAG = [100.0, 10000.0, 0.1, 0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.1, 0.1]
REF_LQR_R = 1.0

import numpy as np
import torch
import torch.nn as nn

STATE_NAMES = ['delta', 'w', 'Eqp', 'psi1d', 'Edp', 'psi2q', 'VR', 'Efd', 'xF', 'x1', 'x2']
N_STATES = 11
IDX = dict((name, i) for i, name in enumerate(STATE_NAMES))


class Plant(object):

    DEFAULT_SCALE = STATE_SCALE

    def __init__(self):
        p = dict(PLANT)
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
        res = float(np.max(np.abs(self.f(self.x_star))))
        dev = float(np.max(np.abs(self.x_star - np.asarray(X_STAR_EXPECTED))))
        if res > 1e-8 or dev > 1e-5:
            raise RuntimeError('plant check failed: max|f(x*)| %.2e, deviation from X_STAR_EXPECTED %.2e; '
                               'PLANT values and X_STAR_EXPECTED do not belong together' % (res, dev))
        return res, dev


class TorchSMIB(object):
    def __init__(self, m, device):
        p = m.p
        self.m = m
        self.dev = device
        self.c = dict(wb=m.wb, H=m.H, D=m.D, Xd=m.Xd, Xq=m.Xq, Xdp=m.Xdp, Xqp=m.Xqp, Xpp=m.Xpp,
                      Xl=m.Xl, a1=m.a1, a2=m.a2, b1=m.b1, b2=m.b2, r=m.r,
                      Xe=p['Xe'], Vinf=p['Vinf'], Tdo=p['Tdo'], Tddo=p['Tddo'], Tqo=p['Tqo'],
                      Tqqo=p['Tqqo'], KA=p['KA'], TA=p['TA'], KE=p['KE'], TE=p['TE'], KF=p['KF'],
                      TF=p['TF'], R=p['R'], T1=p['T1'], T2=p['T2'], T3=p['T3'], Dt=p['Dt'],
                      W0=p['W0'], satA=m.satA, satB=m.satB, Vref=m.Vref, Pref=m.Pref)

    def sat(self, E):
        c = self.c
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


def mlp(n_in, hidden, n_out, act=nn.Softplus):
    layers, k = [], n_in
    for h in hidden:
        layers += [nn.Linear(k, h), act()]
        k = h
    layers.append(nn.Linear(k, n_out))
    return nn.Sequential(*layers)


class Features(object):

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

    def __init__(self, feats):
        super(Critic, self).__init__()
        self.feats = feats
        self.phi = mlp(12, PHI_HIDDEN, PHI_OUT)

    def forward(self, x):
        ebar, e_n = self.feats(x)
        z = self.phi(ebar) - self.phi(torch.zeros(1, 12, device=x.device))
        return (z * z).sum(1) + EPS_V * (e_n * e_n).sum(1)


class Actor(nn.Module):

    def __init__(self, feats):
        super(Actor, self).__init__()
        self.feats = feats
        self.net = mlp(12, ACTOR_HIDDEN, 2, act=nn.ReLU)

    def forward(self, x, deterministic=False):
        ebar, _ = self.feats(x)
        o = self.net(ebar)
        o0 = self.net(torch.zeros(1, 12, device=x.device))
        mu, log_std = o[:, 0] - o0[:, 0], torch.clamp(o[:, 1], -5.0, 1.0)
        std = torch.exp(log_std)
        z = mu if deterministic else mu + std * torch.randn_like(mu)
        t = torch.tanh(z)
        logp = (-0.5 * ((z - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
                - torch.log(DU_MAX * (1.0 - t * t) + 1e-6))
        return DU_MAX * t, logp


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
        keep = e['pert'] == 0
        X.append(e['x'][:K][keep])
        XN.append(e['x'][1:K + 1][keep])
        U.append(e['u'][keep])
        D.append(e['done'][keep])
        T.append(np.full(int(keep.sum()), e['type']))
        E.append(np.full(int(keep.sum()), i))
    return (np.concatenate(X), np.concatenate(U), np.concatenate(XN), np.concatenate(D).astype(float),
            np.concatenate(T), np.concatenate(E))


def branch_points(eps, idx, dt):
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


class Cost(object):

    def __init__(self, m, umax):
        self.umax = umax
        self.Ru = W_UMAX_COST / (2.0 * umax * umax * math.log(2.0))
        self.beta = 1.0
        self.Cs = 1.0

    def W(self, u):
        s = torch.clamp(u / self.umax, -1.0 + 1e-6, 1.0 - 1e-6)
        g = torch.xlogy(1.0 + s, 1.0 + s) + torch.xlogy(1.0 - s, 1.0 - s)
        return self.Ru * self.umax * self.umax * g

    def pen_raw(self, Vdot, V):
        return torch.clamp(Vdot + ALPHA * V, min=0.0)

    def __call__(self, eQe, Vr, Vd0, s, u):
        return (eQe + self.W(u) + self.beta * self.pen_raw(Vd0 + s * u, Vr)) / self.Cs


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


def en2_np(m, x):
    en = m.error(x) / np.asarray(m.DEFAULT_SCALE)
    return float(np.dot(en, en))


def clf_filter(m, x, u_rl, V, gV):
    umax = m.p['umax']
    a = float(np.dot(gV, m.f(x, 0.0)))
    bg = float(np.dot(gV, m.g))
    marg = ALPHA * V + DEC_MU * en2_np(m, x)
    h = a + bg * u_rl + marg
    if h <= 0.0:
        return u_rl, 0.0
    lam = h / (bg * bg + 1.0 / FILTER_RHO)
    u = max(-umax, min(umax, u_rl - lam * bg))
    return u, max(0.0, a + bg * u + marg)


def main():
    global RUN_DIR
    if '--run-dir' in sys.argv:
        RUN_DIR = os.path.abspath(sys.argv[sys.argv.index('--run-dir') + 1])
    if '--eval-only' in sys.argv:
        seed_eval_only()
        return
    n_steps = N_STEPS
    if '--steps' in sys.argv:
        n_steps = int(sys.argv[sys.argv.index('--steps') + 1])
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)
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

    m = Plant()
    plant_res, plant_dev = m.check()
    P = m.reference_lyapunov(alpha=ALPHA)
    dt = m.p['delt'] * m.p['steps_per_ctrl']
    gamma = 1.0 - dt / HORIZON_S
    umax = m.p['umax']
    tm = TorchSMIB(m, dev)
    feats = Features(m, dev)

    xt = m.x_star + 0.05 * rng.randn(64, N_STATES) * np.asarray(m.DEFAULT_SCALE)
    ut = rng.uniform(-umax, umax, 64)
    f_np = np.array([m.f(xx, uu) for xx, uu in zip(xt, ut)])
    with torch.no_grad():
        f_t = tm.f(torch.tensor(xt, dtype=torch.float64), torch.tensor(ut, dtype=torch.float64)).numpy()
    f_err = float(np.max(np.abs(f_np - f_t)) / (np.max(np.abs(f_np)) + 1e-12))
    if f_err > 1e-9:
        raise RuntimeError('torch f differs from Plant.f (rel %.2e)' % f_err)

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

    all_x = np.concatenate([e['x'] for e in eps])
    E_all = all_x - m.x_star
    E_all[:, 0] = np.arctan2(np.sin(E_all[:, 0]), np.cos(E_all[:, 0]))
    Vr_all = np.einsum('ij,jk,ik->i', E_all, P, E_all)
    env = dict(max_angle_deg=float(np.degrees(np.abs(E_all[:, 0]).max())),
               max_speed=float(np.abs(E_all[:, 1]).max()), max_Vref=float(Vr_all.max()))

    cost = Cost(m, umax)
    tt = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    with torch.no_grad():
        raw = cost.pen_raw(tt(Vd0 + S * U), tt(Vr)).cpu().numpy()
    viol = raw > 0
    if viol.any():
        cost.beta = K_PEN * float(np.median(eQe)) / float(np.median(raw[viol]))
    with torch.no_grad():
        c_data = cost(tt(eQe), tt(Vr), tt(Vd0), tt(S), tt(U)).cpu().numpy()
    cost.Cs = float(np.mean(c_data))
    b_vec = np.zeros(N_STATES)
    b_vec[IDX['x1']] = 1.0 - math.exp(-dt / m.p['T1'])

    Xt, Ut, XNt, DNt = tt(X), tt(U), tt(XN), tt(DN)
    eQet, Vrt, Vd0t, St = tt(eQe), tt(Vr), tt(Vd0), tt(S)
    bt = tt(b_vec)
    ugrid = torch.linspace(-umax, umax, N_ACTION_GRID, device=dev)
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
    log_lN = torch.zeros(1, device=dev, requires_grad=True)
    log_lS = torch.zeros(1, device=dev, requires_grad=True)
    lam_list = (log_temp, log_lcql, log_lN, log_lS)
    opt_l = torch.optim.Adam([log_temp, log_lcql], lr=LR_LAGRANGE)
    opt_l.add_param_group({'params': [log_lN, log_lS]})

    def snapshot(at_step):
        return dict(step=at_step, critic=copy.deepcopy(critic.state_dict()),
                    critic_t=copy.deepcopy(critic_t.state_dict()), actor=copy.deepcopy(actor.state_dict()),
                    opt_v=copy.deepcopy(opt_v.state_dict()), opt_pi=copy.deepcopy(opt_pi.state_dict()),
                    opt_l=copy.deepcopy(opt_l.state_dict()),
                    lam=[t_.detach().clone() for t_ in lam_list])

    def restore(sn):
        critic.load_state_dict(sn['critic'])
        critic_t.load_state_dict(sn['critic_t'])
        actor.load_state_dict(sn['actor'])
        opt_v.load_state_dict(sn['opt_v'])
        opt_pi.load_state_dict(sn['opt_pi'])
        opt_l.load_state_dict(sn['opt_l'])
        with torch.no_grad():
            for t_, v_ in zip(lam_list, sn['lam']):
                t_.copy_(v_)

    def weights_finite():
        return all(bool(torch.isfinite(p_).all()) for net in (critic, actor) for p_ in net.parameters())

    def save_cpu(net, name):
        torch.save({k_: v_.detach().cpu() for k_, v_ in net.state_dict().items()}, os.path.join(RUN_DIR, name))

    debug_path = os.path.join(RUN_DIR, 'nan_debug.txt')
    best = dict(value=float('inf'), err=float('inf'), step=0, row=None)
    n_restores = 0

    def Q_of(Vnet, xk, xn, uk, u, q):
        if u.dim() == 1:
            xs = xn + bt[None, :] * (u - uk)[:, None]
            return cost(q[0], q[1], q[2], q[3], u) * dt + gamma * Vnet(xs)
        B, G = u.shape
        xs = xn[:, None, :] + bt[None, None, :] * (u - uk[:, None])[:, :, None]
        Vs = Vnet(xs.reshape(B * G, N_STATES)).reshape(B, G)
        cq = cost(q[0][:, None], q[1][:, None], q[2][:, None], q[3][:, None], u)
        return cq * dt + gamma * Vs, Vs

    def cpu_copies():
        fc = Features(m, cpu)
        c_, a_ = Critic(fc), Actor(fc)
        c_.load_state_dict({k_: v_.detach().cpu() for k_, v_ in critic.state_dict().items()})
        a_.load_state_dict({k_: v_.detach().cpu() for k_, v_ in actor.state_dict().items()})
        return c_.eval(), a_.eval()

    def ustar_of(xk):
        with torch.enable_grad():
            xg = xk.detach().clone().requires_grad_(True)
            g, = torch.autograd.grad(critic(xg).sum(), xg)
        g = g.detach()
        return -umax * torch.tanh(cost.Cs * g[:, IDX['x1']] / (2.0 * cost.Ru * umax * m.p['T1']))

    def in_envelope(xs):
        e = xs - xst
        e = torch.cat([torch.atan2(torch.sin(e[:, :1]), torch.cos(e[:, :1])), e[:, 1:]], 1)
        return ((e @ Pt) * e).sum(1) <= vref_max

    def sample_shells(B):
        out, n_have = [], 0
        for _ in range(20):
            d = torch.randn(B * 4, N_STATES, device=dev)
            d = d / d.norm(dim=1, keepdim=True)
            r = torch.exp(math.log(SHELL_R_MIN) + (math.log(SHELL_R_MAX) - math.log(SHELL_R_MIN))
                          * torch.rand(B * 4, 1, device=dev))
            xs = xst[None, :] + r * d * sct[None, :]
            xs = xs[in_envelope(xs)]
            out.append(xs)
            n_have += xs.shape[0]
            if n_have >= B:
                break
        return torch.cat(out, 0)[:B]

    n_h = N_EVAL_STARTS // 2
    top = np.argsort(Vrv)[-max(n_h, len(Vrv) // 10):]
    starts = np.concatenate([Xv[rng.choice(len(Xv), size=N_EVAL_STARTS - n_h, replace=False)],
                             Xv[rng.choice(top, size=n_h, replace=False)]])

    rho = math.exp(-ALPHA * NSTEP_N * dt)
    h_roll = dt / ROLL_SUBSTEPS
    om_ang = math.radians(OMEGA_ANGLE_DEG)

    def omega_t(x):
        e = x - xst
        dd = torch.abs(torch.atan2(torch.sin(e[:, 0]), torch.cos(e[:, 0])))
        a, w = dd / om_ang, torch.abs(e[:, 1]) / OMEGA_SPEED
        return (a <= 1.0) & (w <= 1.0), torch.relu(a - 1.0) + torch.relu(w - 1.0)

    def rk4_t(x, u):
        for _ in range(ROLL_SUBSTEPS):
            k1 = tm.f(x, u)
            k2 = tm.f(x + 0.5 * h_roll * k1, u)
            k3 = tm.f(x + 0.5 * h_roll * k2, u)
            k4 = tm.f(x + h_roll * k3, u)
            x = x + (h_roll / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x

    def rollout_t(x0, train):
        x = x0.detach().clone().requires_grad_(True)
        V0, exc = None, []
        for k in range(NSTEP_N):
            if not train:
                x = x.detach().requires_grad_(True)
            V = critic(x)
            gV, = torch.autograd.grad(V.sum(), x, create_graph=train)
            us = -umax * torch.tanh(cost.Cs * gV[:, IDX['x1']] / (2.0 * cost.Ru * umax * m.p['T1']))
            du, _ = actor(x, deterministic=True)
            u = torch.clamp(us + du, -umax, umax)
            if not train:
                u = u.detach()
            if k == 0:
                V0 = V
            x = rk4_t(x, u)
            exc.append(omega_t(x)[1])
        VN = critic(x)
        if not train:
            V0, VN = V0.detach(), VN.detach()
            exc = [e_.detach() for e_ in exc]
        return V0, VN, torch.stack(exc, 1)

    def starts_outside(B):
        out = []
        for _ in range(20):
            j_ = torch.randint(0, Xt.shape[0], (B,), device=dev)
            xs = torch.cat([Xt[j_], sample_shells(B)], 0)
            xs = xs[~omega_t(xs)[0]]
            out.append(xs)
            if sum(o_.shape[0] for o_ in out) >= B:
                break
        xs = torch.cat(out, 0)
        return xs[torch.randperm(xs.shape[0], device=dev)[:B]]

    def starts_inside(B):
        xs = xst[None, :].repeat(B, 1)
        xs[:, 0] = xs[:, 0] + om_ang * (2.0 * torch.rand(B, device=dev) - 1.0)
        xs[:, 1] = xs[:, 1] + OMEGA_SPEED * (2.0 * torch.rand(B, device=dev) - 1.0)
        d = torch.randn(B, N_STATES - 2, device=dev)
        xs[:, 2:] = xs[:, 2:] + 0.1 * torch.rand(B, 1, device=dev) * d * sct[None, 2:]
        return xs

    def nstep_certify(n):
        res_o, res_i = [], []
        for k in range(0, n, 1024):
            b = min(1024, n - k)
            xo = starts_outside(b)
            V0, VN, _ = rollout_t(xo, train=False)
            res_o.append(torch.stack([V0, (VN > rho * V0).float()], 1))
            xi = starts_inside(max(1, b // 2))
            _, _, ex = rollout_t(xi, train=False)
            res_i.append((ex.max(1)[0] > 0).float())
        ro, ri = torch.cat(res_o, 0), torch.cat(res_i, 0)
        badv = ro[ro[:, 1] > 0, 0]
        return dict(n_out=int(ro.shape[0]), viol_out=float(ro[:, 1].mean()),
                    c_N=float(badv.min()) if badv.numel() else float('nan'),
                    n_in=int(ri.shape[0]), leave_in=float(ri.mean()))

    log_path = os.path.join(RUN_DIR, 'train_log.csv')
    flog = open(log_path, 'w')
    cols = ['step', 'L_bell', 'cql_gap', 'd53', 'nstep', 'stay',
            'lam_cql', 'lam_N', 'lam_stay', 'temp',
            'pi_loss', 'val_bell', 'val_nstep_data',
            'ev_max_angle', 'ev_final_err', 'ev_reach', 'ev_stay', 'ev_t_reach', 'ev_traj_nviol', 'ev_filt_frac', 'ev_s_max',
            'zero_max_angle', 'zero_final_err', 'zero_reach',
            'cert_viol_out', 'cert_c_N', 'cert_leave_in', 'lyap_score', 'elapsed_s']
    flog.write(','.join(cols) + '\n')

    Xvt, XNvt, Uvt = tt(Xv), tt(XNv), tt(Uv)
    qv = [tt(eQev), tt(Vrv), tt(Vd0v), tt(Sv)]

    def val_metrics():
        with torch.no_grad():
            j = torch.randint(0, len(Xv), (4096,), device=dev)
            xk, xn, uk = Xvt[j], XNvt[j], Uvt[j]
            q = [a[j] for a in qv]
            y = Q_of(critic_t, xk, xn, uk, uk, q)
            vb = float(((critic(xk) - y) ** 2).mean())
        xo = Xvt[torch.randint(0, len(Xv), (2048,), device=dev)]
        xo = xo[~omega_t(xo)[0]][:1024]
        if xo.shape[0] == 0:
            return vb, 0.0
        V0, VN, _ = rollout_t(xo, train=False)
        return vb, float((VN > rho * V0).float().mean())

    last_good = snapshot(0)
    stats = {}
    last = None
    zero = torch.zeros((), device=dev)
    for step in range(1, n_steps + 1):
        j = torch.randint(0, Xt.shape[0], (BATCH,), device=dev)
        xk, uk, xn, dn = Xt[j], Ut[j], XNt[j], DNt[j]
        q = [eQet[j], Vrt[j], Vd0t[j], St[j]]
        temp = log_temp.exp().detach()
        lcql = log_lcql.exp().detach()
        lN = log_lN.exp().detach()
        lS = log_lS.exp().detach()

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

        if bps:
            Qs = cost(BPq[0], BPq[1], BPq[2], BPq[3], BPus) * dt + gamma * critic(BPxs)
            Qdd = cost(BPq[0], BPq[1], BPq[2], BPq[3], BPud) * dt + gamma * critic(BPxd)
            with torch.no_grad():
                vio_d = (BPq[2] + BPq[3] * BPud + ALPHA * BPq[1]) > 0
                vio_s = (BPq[2] + BPq[3] * BPus + ALPHA * BPq[1]) > 0
                msk = (vio_d & ~vio_s).float()
            d53 = (torch.relu(Qs - Qdd + D53_MARGIN) * msk).sum() / torch.clamp(msk.sum(), min=1.0)
        else:
            d53 = zero

        do_n = (step % NSTEP_EVERY == 0) or step == 1
        if do_n:
            V0, VN, _ = rollout_t(starts_outside(N_ROLL_OUT), train=True)
            nstep = (torch.relu(VN - rho * V0) / V0.detach().clamp(min=1e-12)).mean()
            _, _, exc_in = rollout_t(starts_inside(N_ROLL_IN), train=True)
            stay = exc_in.max(1)[0].mean()
        else:
            VN = nstep = stay = zero

        loss_v = (L_bell + lcql * (cql_gap - CQL_TARGET_GAP) + D53_WEIGHT * d53
                  + lN * (nstep - NSTEP_TOL) + lS * (stay - STAY_TOL))

        terms = dict(L_bell=L_bell, cql_gap=cql_gap, d53=d53, V_k_max=Vk.max(),
                     target_y_max=y.abs().max(), Qgrid_max=Qg.abs().max(), logp_min=logp.min(),
                     nstep=nstep, stay=stay, V_roll_max=VN.max())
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
        opt_pi.zero_grad()
        loss_v.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt_v.step()

        us = ustar_of(xk)
        du, logp = actor(xk)
        upi = torch.clamp(us + du, -umax, umax)
        Qpi = cost(q[0], q[1], q[2], q[3], upi) * dt + gamma * critic(xn + bt[None, :] * (upi - uk)[:, None])
        pi_loss = (Qpi + temp * logp).mean()
        pi_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), ACTOR_GRAD_CLIP)
        opt_pi.step()
        critic.zero_grad()

        l_loss = (-(log_temp * (logp.detach() + ENTROPY_TARGET).mean())
                  - log_lcql * (cql_gap.detach() - CQL_TARGET_GAP)
                  - (log_lN * (nstep.detach() - NSTEP_TOL) if do_n else 0.0 * log_lN)
                  - (log_lS * (stay.detach() - STAY_TOL) if do_n else 0.0 * log_lS))
        opt_l.zero_grad()
        l_loss.sum().backward()
        opt_l.step()
        with torch.no_grad():
            for t_ in (log_lcql, log_lN, log_lS):
                t_.clamp_(-10.0, 10.0)
            log_temp.clamp_(-12.0, 2.0)

        with torch.no_grad():
            for pt_, p_ in zip(critic_t.parameters(), critic.parameters()):
                pt_.mul_(1.0 - TAU).add_(TAU * p_)

        for k_, v_ in (('L_bell', L_bell), ('cql_gap', cql_gap), ('d53', d53), ('pi_loss', pi_loss)):
            stats.setdefault(k_, []).append(float(v_.detach()))
        if do_n:
            stats.setdefault('nstep', []).append(float(nstep.detach()))
            stats.setdefault('stay', []).append(float(stay.detach()))

        if step % EVAL_EVERY == 0 or step == n_steps:
            vb, vn = val_metrics()
            c_cpu, a_cpu = cpu_copies()
            ev = evaluate_region(m, c_cpu, a_cpu, cost, starts, cpu, rho)
            cert = nstep_certify(CERT_NSTEP_EVAL)
            row = [step] + [np.mean(stats[k_]) for k_ in ('L_bell', 'cql_gap', 'd53', 'nstep', 'stay')]
            row += [log_lcql.exp().item(), log_lN.exp().item(), log_lS.exp().item(),
                    log_temp.exp().item(), np.mean(stats['pi_loss'])]
            r, z = ev['rl'], ev['zero']
            row += [vb, vn, r['max_angle'], r['final_err'], r['reach'], r['stay'], r['t_reach'], r['traj_nviol'],
                    r['filt_frac'], r['s_max'], z['max_angle'], z['final_err'], z['reach'],
                    cert['viol_out'], cert['c_N'], cert['leave_in']]
            comp = dict(no_reach=1.0 - r['reach'], leave=1.0 - r['stay'], traj_nviol=r['traj_nviol'],
                        samp_nviol=cert['viol_out'], filt=r['filt_frac'])
            lyap_score = sum(BEST_WEIGHTS[k_] * comp[k_] for k_ in BEST_WEIGHTS)
            row += [lyap_score, time.time() - t0]
            flog.write(','.join('%.6g' % v for v in row) + '\n')
            flog.flush()
            print('step %d  bell %.3e  cql %.3e  nstep %.3e  stay %.3e  lam N/stay %.3g/%.3g  val N-step viol %.3f  '
                  'eval: reach %.2f stay %.2f t_reach %.2f s, traj N-viol %.3f, final err %.4f (u=0 %.3f, reach %.2f), '
                  'max angle %.2f, filter %.3f  cert: out viol %.4f, inside leave %.4f  score %.4f'
                  % (step, row[1], row[2], row[4], row[5], row[7], row[8], vn, r['reach'], r['stay'], r['t_reach'],
                     r['traj_nviol'], r['final_err'], z['final_err'], z['reach'], r['max_angle'], r['filt_frac'],
                     cert['viol_out'], cert['leave_in'], lyap_score))
            stats = {}
            last = (row, ev, vb, vn, cert)
            if all(np.isfinite(v_) for i_, v_ in enumerate(row) if cols[i_] not in ('cert_c_N', 'ev_t_reach')) \
                    and weights_finite():
                last_good = snapshot(step)
                ck_dir = os.path.join(RUN_DIR, 'checkpoints')
                if not os.path.isdir(ck_dir):
                    os.makedirs(ck_dir)
                save_cpu(critic, os.path.join('checkpoints', 'critic_%06d.pt' % step))
                save_cpu(actor, os.path.join('checkpoints', 'actor_%06d.pt' % step))
                err = r['final_err']
                metric = lyap_score
                better = err <= BEST_ERR_MAX and (metric < best['value']
                                                  or (metric == best['value'] and err < best['err']))
                if better:
                    best = dict(value=metric, err=err, step=step, row=row, ev=ev, comp=comp, cert=cert)
                    save_cpu(critic, 'critic_best.pt')
                    save_cpu(actor, 'actor_best.pt')
                    with open(os.path.join(RUN_DIR, 'best.txt'), 'w') as fh:
                        fh.write('best checkpoint: step %d, region score %.6g\n' % (step, metric))
                        fh.write('  region score %.4f = (1 - reach) %.4f + (1 - stay) %.4f + trajectory N-step violation %.4f '
                                 '+ sample N-step violation %.4f + filter active %.4f (weights %s)\n'
                                 % (lyap_score, comp['no_reach'], comp['leave'], comp['traj_nviol'], comp['samp_nviol'],
                                    comp['filt'], json.dumps(BEST_WEIGHTS)))
                        fh.write('  closed loop: final |e_n| %.6g (eligible if <= %.3g), time to reach Omega %.3f s, '
                                 'max angle %.3f deg, s max %.4g; u = 0: final |e_n| %.6g, reach %.2f\n'
                                 % (err, BEST_ERR_MAX, r['t_reach'], r['max_angle'], r['s_max'], z['final_err'],
                                    z['reach']))
                        fh.write('  N-step certificate: outside Omega violating %.4f (c_N %.4g), inside Omega leaving %.4f\n'
                                 % (cert['viol_out'], cert['c_N'], cert['leave_in']))
                    print('  new best checkpoint at step %d (region score %.4g, final err %.3g)' % (step, metric, err))
    flog.close()

    torch.save({k_: v_.detach().cpu() for k_, v_ in critic.state_dict().items()}, os.path.join(RUN_DIR, 'critic.pt'))
    torch.save({k_: v_.detach().cpu() for k_, v_ in actor.state_dict().items()}, os.path.join(RUN_DIR, 'actor.pt'))
    exp = {}
    for name, net in (('phi', critic.phi), ('actor', actor.net)):
        for k_, v_ in net.state_dict().items():
            exp['%s.%s' % (name, k_)] = v_.cpu().numpy()
    exp.update(x_star=m.x_star, scale=sc, eps_v=EPS_V, du_max=DU_MAX, umax=umax, Ru=cost.Ru, Cs=cost.Cs,
               alpha=ALPHA, gamma=gamma, dt=dt, dec_mu=DEC_MU, actor_mean_offset=1,
               nstep_n=NSTEP_N, nstep_rho=rho, omega_angle_deg=OMEGA_ANGLE_DEG, omega_speed=OMEGA_SPEED,
               filter_mode='nstep')
    np.savez(os.path.join(RUN_DIR, 'export.npz'), **exp)

    settings = dict((k_, v_) for k_, v_ in globals().items() if k_.isupper() and isinstance(v_, (int, float, str, tuple)))
    settings['DEVICE_USED'] = dev_info
    settings['BEST_WEIGHTS'] = BEST_WEIGHTS
    settings['NSTEP_RHO'] = rho
    with open(os.path.join(RUN_DIR, 'settings.txt'), 'w') as fh:
        fh.write(json.dumps(settings, indent=1, sort_keys=True, default=str))

    if last is None:
        print('no evaluation completed; nothing to report')
        return

    cert_f = nstep_certify(CERT_NSTEP_FINAL)
    cert_lines = ['N-step certificate (sample based, nominal model, deterministic policy without filter)',
                  '  condition outside Omega: V(x_{k+%d}) <= %.4f V(x_k); inside Omega: stay in Omega for %d steps'
                  % (NSTEP_N, rho, NSTEP_N),
                  '  Omega: |delta - delta*| <= %.3g deg, |w - 1| <= %.3g' % (OMEGA_ANGLE_DEG, OMEGA_SPEED),
                  '  outside Omega: %d samples (data states + shells), violating fraction %.5f, smallest V among violating %s'
                  % (cert_f['n_out'], cert_f['viol_out'],
                     ('%.5g' % cert_f['c_N']) if np.isfinite(cert_f['c_N']) else 'none (no violation)'),
                  '  inside Omega: %d samples, fraction leaving Omega within %d steps %.5f'
                  % (cert_f['n_in'], NSTEP_N, cert_f['leave_in']),
                  '  not covered: nominal model vs PSS/E mismatch; states between samples; windows longer than N steps']
    with open(os.path.join(RUN_DIR, 'certificate.txt'), 'w') as fh:
        fh.write('\n'.join(cert_lines) + '\n')

    row, ev, vb, vn, cert = last
    r, z = ev['rl'], ev['zero']
    rep = ['train_cql_lyap_nstep_eval.py report', '',
           'episodes: %d (train %d, val %d), transitions: train %d, val %d, branch points (D53): %d'
           % (len(eps), len(tr_idx), len(va_idx), len(X), len(Xv), len(bps)),
           'training device: %s (evaluation on cpu)' % dev_info,
           'torch f check: max relative difference %.2e' % f_err,
           'plant (hard-coded): max |f(x*)| %.2e, x* deviation from X_STAR_EXPECTED %.2e' % (plant_res, plant_dev),
           'data envelope (D61): max angle dev %.3f deg, max speed dev %.4e, max V_ref %.4g'
           % (env['max_angle_deg'], env['max_speed'], env['max_Vref']),
           'gamma %.5f (horizon %.3f s), dt %.5f s, R_u %.4g, beta %.4g, C_s %.4g'
           % (gamma, HORIZON_S, dt, cost.Ru, cost.beta, cost.Cs),
           'N-step condition: N %d (%.3f s), rho %.4f, Omega |d delta| <= %.3g deg, |d w| <= %.3g'
           % (NSTEP_N, NSTEP_N * dt, rho, OMEGA_ANGLE_DEG, OMEGA_SPEED),
           'steps %d, time %.1f s' % (n_steps, time.time() - t0),
           'restores after non-finite values: %d (see nan_debug.txt)' % n_restores,
           ('best checkpoint (critic_best.pt, actor_best.pt): step %d, region score %.4g, final |e_n| %.4g'
            % (best['step'], best['value'], best['err'])) if best['row'] is not None
           else 'best checkpoint: none (no evaluation with final |e_n| <= BEST_ERR_MAX %.3g)' % BEST_ERR_MAX,
           'checkpoints of every evaluation kept in checkpoints/', '',
           'final (last %d steps): L_bell %.3e, cql_gap %.3e, d53 %.3e, N-step %.3e, stay %.3e'
           % (min(EVAL_EVERY, n_steps), row[1], row[2], row[3], row[4], row[5]),
           'lambda_cql %.4g, lambda_N %.4g, lambda_stay %.4g, temperature %.3e' % (row[6], row[7], row[8], row[9]),
           'validation: Bellman MSE %.3e, N-step violation fraction (validation states outside Omega) %.4f' % (vb, vn), '',
           'closed loop, Python model, %d validation starts, %.0f s:' % (len(starts), EVAL_T),
           '  %-20s %8s %8s %10s %12s %12s %10s %10s %9s'
           % ('', 'reach', 'stay', 't_reach s', 'traj N-viol', 'final |e_n|', 'max angle', 'filter', 's max'),
           '  %-20s %8.3f %8.3f %10.3f %12.4f %12.4g %10.3f %10.4f %9.3g'
           % ('RL + N-step filter', r['reach'], r['stay'], r['t_reach'], r['traj_nviol'], r['final_err'],
              r['max_angle'], r['filt_frac'], r['s_max']),
           '  %-20s %8.3f %8.3f %10.3f %12s %12.4g %10.3f %10s %9s'
           % ('u = 0', z['reach'], z['stay'], z['t_reach'], '-', z['final_err'], z['max_angle'], '-', '-'),
           ''] + cert_lines
    text = '\n'.join(rep)
    with open(os.path.join(RUN_DIR, 'report.txt'), 'w') as fh:
        fh.write(text + '\n')
    print(text)

    if '--no-seed-eval' not in sys.argv:
        seed_evaluation(m, Xv, Vrv, cost.Cs, rho, dt)


def omega_np(m, x):
    e = m.error(x)
    return abs(math.degrees(e[0])) <= OMEGA_ANGLE_DEG and abs(e[1]) <= OMEGA_SPEED


def predict_V_after_N(m, critic, actor, cost, x, dev, dt, h):
    xp = np.array(x, dtype=float)
    sub = int(round(dt / h))
    for _ in range(NSTEP_N):
        u, _, _ = policy_u(critic, actor, cost, m, xp, dev)
        for _ in range(sub):
            xp = m.rk4_step(xp, u, h)
        if not np.all(np.isfinite(xp)):
            return float('inf')
    return grad_V(critic, xp, dev)[0]


def rollout_region(m, x0, ctrl, T, dt, h, rho):
    x = np.array(x0, dtype=float)
    n = int(round(T / dt))
    sub = int(round(dt / h))
    maxd, nfilt, smax = 0.0, 0, 0.0
    Vs, outs = [], []
    k_in, left = None, False
    for k in range(n):
        u, act, s, V = ctrl(x)
        Vs.append(V)
        outs.append(not omega_np(m, x))
        nfilt += bool(act)
        smax = max(smax, s)
        for _ in range(sub):
            x = m.rk4_step(x, u, h)
        maxd = max(maxd, abs(math.degrees(m.error(x)[0])))
        inside = omega_np(m, x)
        if inside and k_in is None:
            k_in = k + 1
        elif k_in is not None and not inside:
            left = True
    en = m.error(x) / np.asarray(m.DEFAULT_SCALE)
    nv, nn_ = 0, 0
    if Vs[0] is not None:
        for k in range(n - NSTEP_N):
            if outs[k]:
                nn_ += 1
                nv += Vs[k + NSTEP_N] > rho * Vs[k]
    reach = k_in is not None
    return (float(reach), float(reach and not left), (k_in * dt) if reach else float('nan'),
            nv / float(max(1, nn_)), float(np.linalg.norm(en)), maxd, nfilt / float(n), smax)


def evaluate_region(m, critic, actor, cost, starts, dev, rho):
    dt = m.p['delt'] * m.p['steps_per_ctrl']
    h = m.p['delt'] / 2.0
    res = {'rl': [], 'zero': []}
    for x0 in starts:
        def c_rl(x):
            u, V, gV = policy_u(critic, actor, cost, m, x, dev)
            if omega_np(m, x):
                return u, False, 0.0, V
            if predict_V_after_N(m, critic, actor, cost, x, dev, dt, h) <= rho * V:
                return u, False, 0.0, V
            uf, s = clf_filter(m, x, u, V, gV)
            return uf, abs(uf - u) > 1e-12 or s > 0.0, s, V
        res['rl'].append(rollout_region(m, x0, c_rl, EVAL_T, dt, h, rho))
        res['zero'].append(rollout_region(m, x0, lambda x: (0.0, False, 0.0, None), EVAL_T, dt, h, rho))
    out = {}
    for k, v in res.items():
        a = np.array(v, dtype=float)
        tr = a[:, 2][np.isfinite(a[:, 2])]
        reached = a[:, 0] > 0
        out[k] = dict(reach=float(a[:, 0].mean()),
                      stay=float(a[reached, 1].mean()) if reached.any() else 0.0,
                      t_reach=float(tr.mean()) if tr.size else float('nan'),
                      traj_nviol=float(a[:, 3].mean()), final_err=float(a[:, 4].mean()),
                      max_angle=float(a[:, 5].max()), filt_frac=float(a[:, 6].mean()), s_max=float(a[:, 7].max()))
    return out


_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
SEED_METRICS = ['reach', 'stay', 't_reach', 'final_err', 'max_angle', 'filt', 'chatter', 'traj_nviol']


def t975(df):
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, df))
    except Exception:
        return _T975[df - 1] if 1 <= df <= 30 else (2.0 if df <= 60 else 1.98 if df <= 120 else 1.96)


def mean_ci(v):
    v = np.asarray([a for a in v if np.isfinite(a)], dtype=float)
    if v.size == 0:
        return float('nan'), float('nan'), 0
    if v.size == 1:
        return float(v[0]), float('nan'), 1
    return float(v.mean()), t975(v.size - 1) * float(v.std(ddof=1)) / math.sqrt(v.size), int(v.size)


def seed_starts(Xv, Vrv, seed):
    rng = np.random.RandomState(EVAL_SEED_BASE + seed)
    n_h = N_EVAL_STARTS // 2
    top = np.argsort(Vrv)[-max(n_h, len(Vrv) // 10):]
    return np.concatenate([Xv[rng.choice(len(Xv), size=N_EVAL_STARTS - n_h, replace=False)],
                           Xv[rng.choice(top, size=n_h, replace=False)]])


_CTRL_CACHE = {}


def build_controller(spec, Cs, rho, dt):
    key = json.dumps(spec, sort_keys=True)
    if key in _CTRL_CACHE:
        return _CTRL_CACHE[key]
    mod = sys.modules[__name__]
    m = mod.Plant()
    m.reference_lyapunov(alpha=ALPHA)
    h = m.p['delt'] / 2.0
    if spec['kind'] == 'zero':
        ctrl = lambda x: (0.0, False, None)
    elif spec['kind'] == 'lqr':
        K = m.lqr_gain()
        umax = m.p['umax']
        ctrl = lambda x: (float(np.clip(-np.dot(K, m.error(x)), -umax, umax)), False, None)
    else:
        cpu = torch.device('cpu')
        feats = mod.Features(m, cpu)
        critic, actor = mod.Critic(feats), mod.Actor(feats)
        critic.load_state_dict(torch.load(spec['critic'], map_location='cpu'))
        actor.load_state_dict(torch.load(spec['actor'], map_location='cpu'))
        critic.eval()
        actor.eval()
        cost = mod.Cost(m, m.p['umax'])
        cost.Cs = Cs
        fmode = spec['filter']

        def ctrl(x):
            u, V, gV = mod.policy_u(critic, actor, cost, m, x, cpu)
            if fmode == 'off':
                return u, False, V
            if fmode == 'nstep':
                if omega_np(m, x):
                    return u, False, V
                if predict_V_after_N(m, critic, actor, cost, x, cpu, dt, h) <= rho * V:
                    return u, False, V
            uf, s_ = mod.clf_filter(m, x, u, V, gV)
            return uf, (abs(uf - u) > 1e-12 or s_ > 0.0), V
    _CTRL_CACHE[key] = (m, ctrl)
    return m, ctrl


def rollout_seed(m, ctrl, x0, dt, rho):
    x = np.array(x0, dtype=float)
    n = int(round(EVAL_T / dt))
    h = m.p['delt'] / 2.0
    sub = int(round(dt / h))
    us, Vs, outs = [], [], []
    nfilt, maxd, k_in, left, broke = 0, 0.0, None, False, False
    for k in range(n):
        u, act, V = ctrl(x)
        us.append(u)
        Vs.append(V)
        outs.append(not omega_np(m, x))
        nfilt += bool(act)
        for _ in range(sub):
            x = m.rk4_step(x, u, h)
        if not np.all(np.isfinite(x)):
            broke, maxd = True, 180.0
            break
        maxd = max(maxd, abs(math.degrees(m.error(x)[0])))
        inside = omega_np(m, x)
        if inside and k_in is None:
            k_in = k + 1
        elif k_in is not None and not inside:
            left = True
    if broke:
        en = float('inf')
    else:
        en = float(np.linalg.norm(m.error(x) / np.asarray(m.DEFAULT_SCALE)))
    ua = np.array(us)
    last = ua[-max(2, int(round(CHATTER_T / dt))):]
    big = np.abs(last) > 0.01
    chatter = float(np.mean((np.sign(last[1:]) != np.sign(last[:-1])) & big[1:] & big[:-1]))
    nv, nn_ = 0, 0
    if Vs[0] is not None:
        for k in range(len(Vs) - NSTEP_N):
            if outs[k]:
                nn_ += 1
                nv += Vs[k + NSTEP_N] > rho * Vs[k]
    reach = k_in is not None
    return dict(reach=float(reach), stay=(float(not left) if reach else float('nan')),
                t_reach=(k_in * dt if reach else float('nan')), final_err=min(en, 1e3), max_angle=min(maxd, 180.0),
                filt=nfilt / float(len(us)), chatter=chatter,
                traj_nviol=(nv / float(nn_) if nn_ else float('nan')))


def _seed_job(job):
    name, spec, seed, starts, Cs, rho, dt = job
    torch.set_num_threads(1)
    m, ctrl = build_controller(spec, Cs, rho, dt)
    t0 = time.time()
    runs = [rollout_seed(m, ctrl, x0, dt, rho) for x0 in starts]
    return name, seed, runs, time.time() - t0


def summarize_seed(runs):
    out = {}
    for k in SEED_METRICS:
        v = np.array([r[k] for r in runs], dtype=float)
        v = v[np.isfinite(v)]
        out[k] = (float(np.median(v)) if k == 'final_err' else float(v.mean())) if v.size else float('nan')
    return out


def select_main_step():
    path = os.path.join(RUN_DIR, 'train_log.csv')
    best, best_step = float('inf'), None
    with open(path) as fh:
        head = fh.readline().strip().split(',')
        i_s, i_l = head.index('step'), head.index('lyap_score')
        for line in fh:
            a = line.strip().split(',')
            try:
                st, sc = int(float(a[i_s])), float(a[i_l])
            except (ValueError, IndexError):
                continue
            ck = os.path.join(RUN_DIR, 'checkpoints', 'critic_%06d.pt' % st)
            if np.isfinite(sc) and sc < best and os.path.exists(ck):
                best, best_step = sc, st
    if best_step is None:
        raise RuntimeError('no checkpoint with a finite region score in %s' % path)
    return best_step


def seed_evaluation(m, Xv, Vrv, Cs, rho, dt):
    out_dir = os.path.join(RUN_DIR, 'seed_eval')
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    n_seeds = int(sys.argv[sys.argv.index('--eval-seeds') + 1]) if '--eval-seeds' in sys.argv else N_EVAL_SEEDS
    n_work = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else N_EVAL_WORKERS
    n_ck = min(N_EVAL_SEEDS_CKPT, n_seeds)
    starts = dict((s, seed_starts(Xv, Vrv, s)) for s in range(max(n_seeds, n_ck)))
    ck_dir = os.path.join(RUN_DIR, 'checkpoints')
    main_step = select_main_step()

    def pol(step, fmode):
        return dict(kind='policy', filter=fmode,
                    critic=os.path.join(ck_dir, 'critic_%06d.pt' % step),
                    actor=os.path.join(ck_dir, 'actor_%06d.pt' % step))
    ctrls = [('region_%d' % main_step, pol(main_step, 'nstep'), n_seeds),
             ('u0', dict(kind='zero'), n_seeds), ('lqr', dict(kind='lqr'), n_seeds)]
    ctrls += [('region_%d_filter_%s' % (main_step, fm), pol(main_step, fm), n_seeds) for fm in ('off', 'every_step')]
    ck_steps = sorted(int(os.path.basename(f)[7:13]) for f in glob.glob(os.path.join(ck_dir, 'critic_*.pt')))
    if n_ck > 0:
        ctrls += [('ckpt_%d' % st, pol(st, 'nstep'), n_ck) for st in ck_steps if st != main_step]
    jobs = [(name, spec, s, starts[s], Cs, rho, dt) for name, spec, ns in ctrls for s in range(ns)]
    print('seed evaluation: %d controllers, %d jobs (%d starts x %.0f s each), main checkpoint step %d, %d worker(s)'
          % (len(ctrls), len(jobs), N_EVAL_STARTS, EVAL_T, main_step, n_work))
    t0 = time.time()
    results = {}
    if n_work > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(n_work) as pool:
            it = pool.imap_unordered(_seed_job, jobs)
            for i, (name, seed, runs, el) in enumerate(it):
                results.setdefault(name, {})[seed] = runs
                print('  [%d/%d] %s seed %d  %.0f s' % (i + 1, len(jobs), name, seed, el))
    else:
        for i, job in enumerate(jobs):
            name, seed, runs, el = _seed_job(job)
            results.setdefault(name, {})[seed] = runs
            print('  [%d/%d] %s seed %d  %.0f s' % (i + 1, len(jobs), name, seed, el))

    names = [c[0] for c in ctrls]
    with open(os.path.join(out_dir, 'per_run.csv'), 'w') as fh:
        fh.write('controller,seed,start,' + ','.join(SEED_METRICS) + '\n')
        for nm in names:
            for sd in sorted(results[nm]):
                for j, r in enumerate(results[nm][sd]):
                    fh.write('%s,%d,%d,' % (nm, sd, j) + ','.join('%.6g' % r[k] for k in SEED_METRICS) + '\n')
    per_seed = dict((nm, dict((sd, summarize_seed(results[nm][sd])) for sd in results[nm])) for nm in names)
    with open(os.path.join(out_dir, 'per_seed.csv'), 'w') as fh:
        fh.write('controller,seed,' + ','.join(SEED_METRICS) + '\n')
        for nm in names:
            for sd in sorted(per_seed[nm]):
                fh.write('%s,%d,' % (nm, sd) + ','.join('%.6g' % per_seed[nm][sd][k] for k in SEED_METRICS) + '\n')
    summ = {}
    for nm in names:
        d = {}
        for k in SEED_METRICS:
            d[k] = mean_ci([per_seed[nm][sd][k] for sd in per_seed[nm]])
        lg = [math.log10(per_seed[nm][sd]['final_err']) for sd in per_seed[nm] if per_seed[nm][sd]['final_err'] > 0]
        mu, ci, n = mean_ci(lg)
        d['final_err_geo'] = (10 ** mu, (10 ** mu - 10 ** (mu - ci), 10 ** (mu + ci) - 10 ** mu), n)
        summ[nm] = d
    with open(os.path.join(out_dir, 'summary.csv'), 'w') as fh:
        fh.write('controller,n_seeds,' + ','.join('%s,%s_ci95' % (k, k) for k in SEED_METRICS)
                 + ',final_err_geomean,final_err_geo_lo,final_err_geo_hi\n')
        for nm in names:
            d = summ[nm]
            g = d['final_err_geo']
            fh.write('%s,%d,' % (nm, d['reach'][2]) + ','.join('%.6g,%.6g' % d[k][:2] for k in SEED_METRICS)
                     + ',%.6g,%.6g,%.6g\n' % (g[0], g[0] - g[1][0], g[0] + g[1][1]))

    def fmt(d, k, p=3):
        mu, ci, n = d[k]
        if not np.isfinite(mu):
            return '-'
        return ('%.*g' % (p, mu)) + ('' if not np.isfinite(ci) or ci == 0 else ' +- %.2g' % ci)
    lines = ['seed evaluation, run %s' % RUN_DIR,
             'closed loop, Python model, %d starts per seed (half random validation states, half top 10 %% V_ref), '
             '%.0f s, starts of seed s from RandomState(%d + s); same starts for every controller'
             % (N_EVAL_STARTS, EVAL_T, EVAL_SEED_BASE),
             'per seed: mean over starts (stay and t_reach over runs that reached Omega; final |e_n| median); '
             'table: mean +- t-based 95 % CI over seeds',
             'Omega: |d delta| <= %.3g deg, |d w| <= %.3g; chatter: share of the last %.1f s with a sign change of u'
             % (OMEGA_ANGLE_DEG, OMEGA_SPEED, CHATTER_T),
             'main checkpoint: step %d (lowest region score in train_log.csv), N-step filter; C_s %.4g; time %.0f s'
             % (main_step, Cs, time.time() - t0), '',
             '%-34s %5s %14s %14s %14s %16s %14s %14s %14s' % ('controller', 'seeds', 'reach', 'stay', 't_reach s',
                                                               'final |e_n|', 'max angle', 'filter', 'chatter')]
    for nm in names:
        d = summ[nm]
        lines.append('%-34s %5d %14s %14s %14s %16s %14s %14s %14s'
                     % (nm, d['reach'][2], fmt(d, 'reach'), fmt(d, 'stay'), fmt(d, 't_reach'), fmt(d, 'final_err'),
                        fmt(d, 'max_angle'), fmt(d, 'filt'), fmt(d, 'chatter')))
    ck_names = sorted([nm for nm in names if nm.startswith('ckpt_')] + ['region_%d' % main_step],
                      key=lambda a: int(a.split('_')[1]))
    ck_summ = {}
    if len(ck_names) > 1:
        for nm in ck_names:
            d = {}
            for k in SEED_METRICS:
                d[k] = mean_ci([per_seed[nm][sd][k] for sd in per_seed[nm] if sd < n_ck])
            lg = [math.log10(per_seed[nm][sd]['final_err']) for sd in per_seed[nm]
                  if sd < n_ck and per_seed[nm][sd]['final_err'] > 0]
            mu, ci, n = mean_ci(lg)
            d['final_err_geo'] = (10 ** mu, (10 ** mu - 10 ** (mu - ci), 10 ** (mu + ci) - 10 ** mu), n)
            ck_summ[nm] = d
        sc = dict((nm, (1 - ck_summ[nm]['reach'][0]) + (1 - ck_summ[nm]['stay'][0]) + ck_summ[nm]['filt'][0])
                  for nm in ck_names)
        b = min(sc, key=lambda a: sc[a])
        lines += ['', 'checkpoints, seeds 0 .. %d (same seeds for every checkpoint): score = (1 - reach) + (1 - stay) + filter'
                  % (n_ck - 1),
                  '  %6s %8s %14s %14s %16s %14s' % ('step', 'score', 'reach', 'stay', 'final |e_n|', 'filter')]
        for nm in ck_names:
            d = ck_summ[nm]
            lines.append('  %6s %8.4f %14s %14s %16s %14s%s' % (nm.split('_')[1], sc[nm], fmt(d, 'reach'), fmt(d, 'stay'),
                                                              fmt(d, 'final_err'), fmt(d, 'filt'),
                                                              '   <- lowest' if nm == b else ''))
    text = '\n'.join(lines)
    with open(os.path.join(out_dir, 'seed_eval_report.txt'), 'w') as fh:
        fh.write(text + '\n')
    print(text)
    seed_eval_figures(out_dir, names, per_seed, summ, main_step, ck_names, ck_summ)


def seed_eval_figures(out_dir, names, per_seed, summ, main_step, ck_names, ck_summ):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        print('matplotlib not available: figures skipped')
        return
    rng = np.random.RandomState(0)
    main = 'region_%d' % main_step

    def dots(ax, group, metric, log=False):
        for i, nm in enumerate(group):
            v = np.array([per_seed[nm][sd][metric] for sd in sorted(per_seed[nm])], dtype=float)
            ax.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=12, alpha=0.5)
            mu, ci, _ = summ[nm][metric]
            ax.errorbar(i, mu, yerr=0 if not np.isfinite(ci) else ci, fmt='D', color='k', ms=5, capsize=4)
        ax.set_xticks(range(len(group)))
        ax.set_xticklabels(group, rotation=30, ha='right')
        if log:
            ax.set_yscale('log')
    group = ['u0', 'lqr', main]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (mt, lab, lg) in zip(axs, [('reach', 'reach Omega', False), ('final_err', 'final |e_n| at %.0f s (median)'
                                                                            % EVAL_T, True), ('stay', 'stay in Omega', False)]):
        dots(ax, group, mt, lg)
        ax.set_ylabel(lab)
    fig.suptitle('mean and 95 % CI over evaluation seeds (dots: seeds)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'seed_comparison.png'), dpi=150)
    plt.close(fig)
    fgroup = [nm for nm in names if nm.startswith(main + '_filter_')] + [main]
    if len(fgroup) > 1:
        fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
        for ax, (mt, lab) in zip(axs, [('stay', 'stay in Omega'), ('filt', 'filter active (share of steps)')]):
            dots(ax, fgroup, mt)
            ax.set_ylabel(lab)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'filter_ablation.png'), dpi=150)
        plt.close(fig)
    if len(ck_names) > 1:
        st = np.array([int(a.split('_')[1]) for a in ck_names]) / 1000.0
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
        for ax, (mt, lab) in zip(axs, [('reach', 'reach Omega'), ('stay', 'stay in Omega'),
                                       ('final_err_geo', 'final |e_n| (geometric mean)')]):
            if mt == 'final_err_geo':
                y = np.array([ck_summ[nm][mt][0] for nm in ck_names])
                e = np.nan_to_num(np.array([ck_summ[nm][mt][1] for nm in ck_names]).T)
                ax.set_yscale('log')
            else:
                y = np.array([ck_summ[nm][mt][0] for nm in ck_names])
                e = np.nan_to_num(np.array([ck_summ[nm][mt][1] for nm in ck_names]))
            ax.errorbar(st, y, yerr=e, fmt='o-', capsize=4)
            ax.set_xlabel('training step (x1000)')
            ax.set_ylabel(lab)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'ckpt_seeds.png'), dpi=150)
        plt.close(fig)


def seed_eval_only():
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)
    m = Plant()
    m.check()
    P = m.reference_lyapunov(alpha=ALPHA)
    dt = m.p['delt'] * m.p['steps_per_ctrl']
    umax = m.p['umax']
    rng.randn(64, N_STATES)
    rng.uniform(-umax, umax, 64)
    eps = load_dataset(m)
    tr_idx, va_idx = split_episodes(eps, rng)
    Xv = transitions(eps, va_idx)[0]
    Ev = Xv - m.x_star
    Ev[:, 0] = np.arctan2(np.sin(Ev[:, 0]), np.cos(Ev[:, 0]))
    Vrv = np.einsum('ij,jk,ik->i', Ev, P, Ev)
    exp_path = os.path.join(RUN_DIR, 'export.npz')
    if os.path.exists(exp_path):
        Cs = float(np.load(exp_path)['Cs'])
    else:
        X, U = transitions(eps, tr_idx)[:2]
        sc = np.asarray(m.DEFAULT_SCALE)
        E = X - m.x_star
        E[:, 0] = np.arctan2(np.sin(E[:, 0]), np.cos(E[:, 0]))
        eQe = (E * E / sc ** 2).sum(1)
        Vr = np.einsum('ij,jk,ik->i', E, P, E)
        tm = TorchSMIB(m, torch.device('cpu'))
        with torch.no_grad():
            F0 = tm.f(torch.tensor(X, dtype=torch.float64), torch.zeros(len(X), dtype=torch.float64)).numpy()
        Vd0 = 2.0 * np.einsum('ij,jk,ik->i', E, P, F0)
        S = 2.0 * E.dot(P).dot(m.g)
        cost = Cost(m, umax)
        tt = lambda a: torch.tensor(a, dtype=torch.float32)
        with torch.no_grad():
            raw = cost.pen_raw(tt(Vd0 + S * U), tt(Vr)).numpy()
            viol = raw > 0
            if viol.any():
                cost.beta = K_PEN * float(np.median(eQe)) / float(np.median(raw[viol]))
            Cs = float(np.mean(cost(tt(eQe), tt(Vr), tt(Vd0), tt(S), tt(U)).numpy()))
    rho = math.exp(-ALPHA * NSTEP_N * dt)
    print('eval-only: run %s, %d validation episodes, %d validation states, C_s %.4g' % (RUN_DIR, len(va_idx), len(Xv), Cs))
    seed_evaluation(m, Xv, Vrv, Cs, rho, dt)


if __name__ == '__main__':
    main()

