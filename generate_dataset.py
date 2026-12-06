# -*- coding: utf-8 -*-
"""
generate_dataset.py  --  Step 4 of the RL-Based Geometric Control project

Generates the offline dataset (decision D40) in PSS/E 33 and saves every
episode to a file.

    300 branched episodes (150 pairs): random input until t_b, then
        branch (a) stabilizing (LQR + noise), branch (b) destabilizing
        (phase-tuned speed/angle feedback)
    300 proper-input episodes: LQR (several weightings) + noise
    150 free-response episodes: u = 0 after the perturbation
    250 random-input episodes: random steps / binary sequences

Every episode starts at the 750 MW equilibrium with a short perturbation
pulse (P_ref or V_ref), so the system starts away from x* while x* stays
the target. The input u is applied with psspy.increment_gref every
4 half-cycles (33.3 ms).
[REVISED 2026-11-30 b] u and P_ref pulses are power values (pu machine base);
the PSS/E back end converts them to GREF increments with R * u (TGOV1 GREF is in
speed units, see SMIBModel.gref_from_pu).

Output (folder DATASET_DIR)
    ep_00000.npz ...      one file per episode (NumPy arrays only)
        t        (K+1,)    time [s]
        x        (K+1, 11) states in smib_model order (STATE_NAMES)
        x_raw    (K+1, 12) raw PSS/E states (GEN 0-5, EXC 0-3, GOV 0-1)
        u        (K,)      control input applied on [t_k, t_k+1), machine base
        pert     (K,)      perturbation active (1) or not (0)
        V_ref    (K+1,)    reference Lyapunov function (D52)
        Vdot_ref (K,)      dV_ref/dt at (x_k, u_k)
        viol     (K,)      1 if Vdot_ref > -ALPHA * V_ref (Lyapunov-violating input)
        done     (K,)      1 at the step where the episode was terminated
        info     (12,)     numeric episode info (see INFO_FIELDS)
    dataset_index.csv     one line per episode (type, perturbation, policy, counts)
    dataset_meta.txt      parameters, state order, reference P scale, mapping

Usage
    python generate_dataset.py                  PSS/E 33 (Python 2.7)
    python generate_dataset.py --model          Python model only (test, any Python)
    python generate_dataset.py --model --n 20   only the first 20 episodes
Existing episode files are skipped, so an interrupted run can be resumed.

Run validate_vs_psse.py first: the PSS/E-to-model state mapping
(SMIBModel.psse_map) must be confirmed before the dataset is generated.
"""
from __future__ import division, print_function

import os
import sys
import math

# ======================================================================
# USER SETTINGS -- edit here
# (model parameters are at the top of smib_model.py)
# ======================================================================
PSSE_PATH = r'C:\Program Files (x86)\PTI\PSSE33\PSSBIN'   # adjust if needed
HERE = os.path.dirname(os.path.abspath(__file__))
SAV_FILE = os.path.join(HERE, 'smib_cnv.sav')
SNP_FILE = os.path.join(HERE, 'smib.snp')
DATASET_DIR = os.path.join(HERE, 'dataset')
TMP_DIR = os.path.join(HERE, 'dataset_tmp')        # branch-point cases and .out files

GEN_BUS, GEN_ID = 1, '1'
BASE_SEED = 20261130            # episode i uses seed BASE_SEED + i

# ---- episode counts (round 1, D40) ----
N_PAIRS = 150                   # branched pairs -> 300 episodes
N_PROPER = 300
N_FREE = 150
N_RANDOM = 250

# ---- timing ----
T_EPISODE = 30.0                # s
TB_RANGE = (1.0, 5.0)           # s, branch time range

# ---- perturbation pulse at t = 0 ----
PERTURB_MODE = 'pulse'          # 'pulse' (applied then removed) or 'step' (kept)
P_PULSE_AMP = (0.02, 0.10)      # pu machine base, |amplitude| range (P_ref, power units)
V_PULSE_AMP = (0.01, 0.03)      # pu, |amplitude| range (V_ref)
PULSE_DUR = (0.2, 1.0)          # s
P_PULSE_SHARE = 0.5             # share of episodes with a P_ref pulse (rest V_ref)

# ---- policies ----
LQR_WEIGHTS = [(1.0, 100.0), (10.0, 1000.0), (100.0, 10000.0)]   # (Q_delta, Q_w)
LQR_Q_OTHER = [0.1, 0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.1, 0.1]  # Eqp..x2
LQR_R = 1.0
LQR_NOISE = (0.0, 0.02)         # std range of Gaussian noise added to LQR input
DESTAB_GAIN = (40.0, 200.0)     # k range of the destabilizing feedback
RANDOM_HOLD = (0.1, 1.0)        # s, hold time of random steps
PRBS_SWITCH_P = 0.15            # switching probability per control step (binary sequence)

# ---- labels and termination ----
ALPHA = 0.1                     # Lyapunov decay rate for violation labels (D52)
DELTA_LIMIT_DEG = 30.0          # terminate if |delta - delta*| exceeds this
DW_LIMIT = 0.01                 # terminate if |w - 1| exceeds this
# ======================================================================
# end of user settings
# ======================================================================

import numpy as np                                   # noqa: E402
sys.path.insert(0, HERE)
from smib_model import SMIBModel, STATE_NAMES, IDX, N_STATES   # noqa: E402

TYPE_CODES = {'branch_stab': 0, 'branch_destab': 1, 'proper': 2, 'free': 3, 'random': 4}
PERT_CODES = {'pref': 0, 'vref': 1}
INFO_FIELDS = ['type', 'pair_id', 'pert_type', 'pert_amp', 'pert_dur', 't_branch',
               'lqr_id', 'noise_std', 'k_destab', 'phi_destab', 'seed', 'n_steps']
RAW_NAMES = (['GEN_%d' % j for j in range(6)] + ['EXC_%d' % j for j in range(4)] +
             ['GOV_%d' % j for j in range(2)])


# ======================================================================
# controllers
# ======================================================================
def lqr_gain(A, b, Q, R):
    """Continuous LQR gain via the stable invariant subspace of the Hamiltonian (NumPy only)."""
    n = A.shape[0]
    B = b.reshape(n, 1)
    Rinv = 1.0 / R
    Hm = np.block([[A, -Rinv * np.dot(B, B.T)], [-Q, -A.T]]) if hasattr(np, 'block') else \
        np.vstack([np.hstack([A, -Rinv * np.dot(B, B.T)]), np.hstack([-Q, -A.T])])
    w, V = np.linalg.eig(Hm)
    Vs = V[:, w.real < 0]
    if Vs.shape[1] != n:
        raise RuntimeError('LQR: stable subspace has dimension %d' % Vs.shape[1])
    X1, X2 = Vs[:n, :], Vs[n:, :]
    P = np.real(np.dot(X2, np.linalg.inv(X1)))
    P = 0.5 * (P + P.T)
    return (Rinv * np.dot(B.T, P)).ravel()


def worst_phase(model):
    """Phase of speed/angle feedback that destabilizes the electromechanical mode fastest."""
    A = model.jacobian()
    ev, Vr = np.linalg.eig(A)
    W = np.linalg.inv(Vr)
    part = np.abs(Vr[IDX['w'], :] * W[:, IDX['w']])
    part[ev.imag <= 0] = -1.0                      # oscillatory modes, positive frequency
    w_em = float(ev[int(np.argmax(part))].imag)    # electromechanical mode frequency
    best = None
    for phi in np.linspace(0.0, 2.0 * math.pi, 145):
        K = np.zeros(N_STATES)
        K[IDX['w']] = math.cos(phi)
        K[IDX['delta']] = math.sin(phi) * w_em / model.wb
        e = np.linalg.eigvals(A + 100.0 * np.outer(model.g, K))
        e = e[e.imag > 0]
        re = float(e[int(np.argmin(np.abs(e.imag - w_em)))].real)
        if best is None or re > best[0]:
            best = (re, phi)
    return best[1], w_em


class Policy(object):
    """u = policy(t, x, e) on the machine base, clipped to +-umax by the caller."""

    def __init__(self, kind, rng, model, params):
        self.kind = kind
        self.rng = rng
        self.m = model
        self.p = params
        self.level = 0.0
        self.t_next_change = 0.0

    def __call__(self, t, x, e):
        umax = self.m.p['umax']
        if self.kind == 'zero':
            return 0.0
        if self.kind == 'lqr':
            u = -float(np.dot(self.p['K'], e))
            return u + self.rng.normal(0.0, self.p['noise']) if self.p['noise'] > 0 else u
        if self.kind == 'destab':
            k, phi, w_em = self.p['k'], self.p['phi'], self.p['w_em']
            return k * (math.cos(phi) * e[IDX['w']] +
                        math.sin(phi) * w_em / self.m.wb * e[IDX['delta']])
        if self.kind == 'steps':
            if t >= self.t_next_change - 1e-12:
                self.level = self.rng.uniform(-umax, umax)
                self.t_next_change = t + self.rng.uniform(*RANDOM_HOLD)
            return self.level
        if self.kind == 'prbs':
            if t < 1e-12 or self.rng.uniform() < PRBS_SWITCH_P:
                self.level = umax * self.p['amp'] * (1.0 if self.rng.uniform() < 0.5 else -1.0)
            return self.level
        raise ValueError(self.kind)


def random_policy(rng, model):
    if rng.uniform() < 0.5:
        return Policy('steps', rng, model, {})
    return Policy('prbs', rng, model, {'amp': rng.uniform(0.3, 1.0)})


# ======================================================================
# simulation back ends
# ======================================================================
class ModelBackend(object):
    """Python model in place of PSS/E (for testing, any Python)."""

    def __init__(self, model):
        self.m = model
        self.saved = {}

    def start(self):
        self.x = self.m.x_star.copy()
        self.t = 0.0
        self.dgref = 0.0
        self.dvref = 0.0

    def gref(self, d):
        self.dgref += d

    def vref(self, d):
        self.dvref += d

    def advance(self, t_to):
        m = self.m
        h = m.p['delt'] / 4.0
        vref0 = m.Vref
        m.Vref = vref0 + self.dvref
        try:
            n = int(round((t_to - self.t) / h))
            for _ in range(n):
                self.x = m.rk4_step(self.x, self.dgref, h)
        finally:
            m.Vref = vref0
        self.t = t_to

    def read(self):
        x = self.x.copy()
        return x, self.m.x_to_raw(x)          # [REVISED 2026-11-30] uses the corrected PSS/E map

    def save_point(self, tag):
        self.saved[tag] = (self.x.copy(), self.t, self.dgref, self.dvref)

    def restore_point(self, tag):
        x, t, g, v = self.saved[tag]
        self.x, self.t, self.dgref, self.dvref = x.copy(), t, g, v


class PsseBackend(object):
    """PSS/E 33 dynamic simulation through psspy."""

    def __init__(self, model):
        if PSSE_PATH not in sys.path:
            sys.path.append(PSSE_PATH)
        os.environ['PATH'] = PSSE_PATH + ';' + os.environ.get('PATH', '')
        import psspy
        import redirect
        redirect.psse2py()
        psspy.psseinit(50)
        psspy.progress_output(6, '', [0, 0])     # silence progress output
        self.psspy = psspy
        self.m = model
        self._i = psspy.getdefaultint()
        self._f = psspy.getdefaultreal()
        if not os.path.isdir(TMP_DIR):
            os.makedirs(TMP_DIR)
        self.index = None

    def _setup(self):
        ps = self.psspy
        ps.dynamics_solution_param_2([self._i] * 8,
                                     [self._f, self._f, self.m.p['delt'], self._f,
                                      self._f, self._f, self._f, self._f])
        if self.index is None:
            ierr, kg = ps.mdlind(GEN_BUS, GEN_ID, 'GEN', 'STATE')
            ierr, ke = ps.mdlind(GEN_BUS, GEN_ID, 'EXC', 'STATE')
            ierr, ko = ps.mdlind(GEN_BUS, GEN_ID, 'GOV', 'STATE')
            self.index = ([kg + j for j in range(6)] + [ke + j for j in range(4)] +
                          [ko + j for j in range(2)])

    def start(self):
        ps = self.psspy
        ps.case(SAV_FILE)
        ps.rstr(SNP_FILE)
        self._setup()
        ierr = ps.strt(0, os.path.join(TMP_DIR, 'episode.out'))
        if ierr != 0:
            raise RuntimeError('strt failed (ierr = %d)' % ierr)
        self.t = 0.0
        self.dgref = 0.0
        self.dvref = 0.0

    def gref(self, d):
        """d: power change in pu (machine base); self.dgref is kept in power units."""
        if d != 0.0:
            # [REVISED 2026-11-30 b] was increment_gref(..., d); GREF is in speed units -> R * d
            self.psspy.increment_gref(GEN_BUS, GEN_ID, self.m.gref_from_pu(d))
            self.dgref += d

    def vref(self, d):
        if d != 0.0:
            self.psspy.increment_vref(GEN_BUS, GEN_ID, d)
            self.dvref += d

    def advance(self, t_to):
        self.psspy.run(0, t_to, 0, 0, 0)
        self.t = t_to

    def read(self):
        raw = []
        for k in self.index:
            ierr, v = self.psspy.dsrval('STATE', k)
            raw.append(v)
        raw = np.array(raw)
        return self.m.raw_to_x(raw), raw       # [REVISED 2026-11-30] uses the corrected PSS/E map

    def save_point(self, tag):
        ps = self.psspy
        ps.save(os.path.join(TMP_DIR, tag + '.sav'))
        ps.snap([-1, -1, -1, -1, -1], os.path.join(TMP_DIR, tag + '.snp'))
        self.saved = (self.t, self.dgref, self.dvref)

    def restore_point(self, tag):
        ps = self.psspy
        ps.case(os.path.join(TMP_DIR, tag + '.sav'))
        ps.rstr(os.path.join(TMP_DIR, tag + '.snp'))
        self._setup()
        self.t, self.dgref, self.dvref = self.saved


# [REVISED 2026-11-30] raw_to_x moved to SMIBModel.raw_to_x (corrected mapping)


# ======================================================================
# one episode
# ======================================================================
class Recorder(object):
    def __init__(self):
        self.t, self.x, self.raw, self.u, self.pert = [], [], [], [], []

    def state(self, t, x, raw):
        self.t.append(t)
        self.x.append(x)
        self.raw.append(raw)

    def step(self, u, pert):
        self.u.append(u)
        self.pert.append(pert)


def run_segment(be, model, rec, policy, k_from, k_to, pert, u_prev, n_steps_total):
    """Run control steps k_from..k_to-1. Returns (u_prev, done_step or None)."""
    dt = model.p['delt'] * model.p['steps_per_ctrl']
    umax = model.p['umax']
    x_star = model.x_star
    for k in range(k_from, k_to):
        t = k * dt
        x = rec.x[-1]
        e = model.error(x)
        u = max(-umax, min(umax, policy(t, x, e)))
        be.gref(u - u_prev)                        # increment_gref uses increments
        u_prev = u
        # perturbation pulse removal inside this control step
        active = 1 if (pert['on'] and t < pert['t_off'] - 1e-12) else 0
        if pert['on'] and t + dt > pert['t_off'] + 1e-12 and t < pert['t_off'] - 1e-12:
            be.advance(pert['t_off'])
            pert_remove(be, pert)
        be.advance(t + dt)
        if pert['on'] and abs(t + dt - pert['t_off']) < 1e-9:
            pert_remove(be, pert)
        rec.step(u, active)
        xn, raw = be.read()
        rec.state(t + dt, xn, raw)
        if (abs(math.degrees(model.error(xn)[0])) > DELTA_LIMIT_DEG or
                abs(xn[IDX['w']] - 1.0) > DW_LIMIT):
            return u_prev, k
    return u_prev, None


def pert_apply(be, pert):
    if pert['type'] == 'pref':
        be.gref(pert['amp'])
    else:
        be.vref(pert['amp'])
    pert['on'] = True


def pert_remove(be, pert):
    if not pert['on'] or PERTURB_MODE != 'pulse':
        return
    if pert['type'] == 'pref':
        be.gref(-pert['amp'])
    else:
        be.vref(-pert['amp'])
    pert['on'] = False


def make_pert(rng, delt):
    if rng.uniform() < P_PULSE_SHARE:
        typ, amp = 'pref', rng.uniform(*P_PULSE_AMP)
    else:
        typ, amp = 'vref', rng.uniform(*V_PULSE_AMP)
    amp *= (1.0 if rng.uniform() < 0.5 else -1.0)
    dur = max(1, int(round(rng.uniform(*PULSE_DUR) / delt))) * delt   # multiple of DELT
    return {'type': typ, 'amp': amp, 'dur': dur, 'on': False}


def finish(model, rec, done_k, info, path):
    x = np.array(rec.x)
    u = np.array(rec.u)
    K = len(u)
    V = np.array([model.V_ref(xx) for xx in x])
    Vd = np.array([model.Vdot_ref(x[k], u[k]) for k in range(K)])
    viol = (Vd > -ALPHA * V[:K]).astype(np.int8)
    done = np.zeros(K, dtype=np.int8)
    if done_k is not None:
        done[-1] = 1
    info = np.array([info[f] for f in INFO_FIELDS], dtype=float)
    info[INFO_FIELDS.index('n_steps')] = K
    np.savez_compressed(path, t=np.array(rec.t), x=x, x_raw=np.array(rec.raw), u=u,
                        pert=np.array(rec.pert, dtype=np.int8), V_ref=V, Vdot_ref=Vd,
                        viol=viol, done=done, info=info)
    return K, int(viol.sum()), int(done.sum())


def base_info(typ, pert, seed):
    return {'type': TYPE_CODES[typ], 'pair_id': -1, 'pert_type': PERT_CODES[pert['type']],
            'pert_amp': pert['amp'], 'pert_dur': pert['dur'], 't_branch': -1.0,
            'lqr_id': -1, 'noise_std': 0.0, 'k_destab': 0.0, 'phi_destab': 0.0,
            'seed': seed, 'n_steps': 0}


# ======================================================================
# main
# ======================================================================
def main():
    use_model = '--model' in sys.argv
    n_limit = None
    if '--n' in sys.argv:
        n_limit = int(sys.argv[sys.argv.index('--n') + 1])

    model = SMIBModel()
    model.reference_lyapunov(alpha=ALPHA)
    dt = model.p['delt'] * model.p['steps_per_ctrl']
    n_steps = int(round(T_EPISODE / dt))

    A = model.jacobian()
    gains = []
    for qd, qw in LQR_WEIGHTS:
        Q = np.diag([qd, qw] + list(LQR_Q_OTHER))
        gains.append(lqr_gain(A, model.g, Q, LQR_R))
    phi, w_em = worst_phase(model)

    be = ModelBackend(model) if use_model else PsseBackend(model)
    if not os.path.isdir(DATASET_DIR):
        os.makedirs(DATASET_DIR)

    # mapping check at the equilibrium
    be.start()
    x0, raw0 = be.read()
    dev = np.max(np.abs(model.error(x0)))
    if dev > 1e-3:
        raise RuntimeError('PSS/E initial state differs from x* by %.3e; check psse_map '
                           '(run validate_vs_psse.py) and SAT_FORM' % dev)

    write_meta(model, gains, phi, w_em, n_steps, use_model)

    plan = ([('pair', i) for i in range(N_PAIRS)] + [('proper', i) for i in range(N_PROPER)] +
            [('free', i) for i in range(N_FREE)] + [('random', i) for i in range(N_RANDOM)])
    index_path = os.path.join(DATASET_DIR, 'dataset_index.csv')
    new_index = not os.path.exists(index_path)
    fidx = open(index_path, 'a')
    if new_index:
        fidx.write('file,type,pair_id,pert_type,pert_amp,pert_dur,t_branch,lqr_id,noise_std,'
                   'k_destab,n_steps,n_viol,terminated\n')

    ep = 0
    for kind, i in plan:
        n_eps = 2 if kind == 'pair' else 1
        names = ['ep_%05d.npz' % (ep + j) for j in range(n_eps)]
        if n_limit is not None and ep >= n_limit:
            break
        if all(os.path.exists(os.path.join(DATASET_DIR, nm)) for nm in names):
            ep += n_eps
            continue
        seed = BASE_SEED + ep
        rng = np.random.RandomState(seed)
        pert = make_pert(rng, model.p['delt'])
        pert['t_off'] = pert['dur'] if PERTURB_MODE == 'pulse' else 1e9

        be.start()
        rec = Recorder()
        x, raw = be.read()
        rec.state(0.0, x, raw)
        pert_apply(be, pert)

        if kind == 'pair':
            kb = int(round(rng.uniform(*TB_RANGE) / dt))
            trunk = random_policy(rng, model)
            u_prev, dk = run_segment(be, model, rec, trunk, 0, kb, pert, 0.0, n_steps)
            tag = 'branch'
            be.save_point(tag)
            trunk_state = (list(rec.t), list(rec.x), list(rec.raw), list(rec.u), list(rec.pert),
                           dict(pert))
            lid = int(rng.randint(len(gains)))
            noise = rng.uniform(*LQR_NOISE)
            kdes = rng.uniform(*DESTAB_GAIN)
            for j, sub in enumerate(['branch_stab', 'branch_destab']):
                if j == 1:
                    be.restore_point(tag)
                    rec = Recorder()
                    (rec.t, rec.x, rec.raw, rec.u, rec.pert, pd) = [list(z) if isinstance(z, list) else z
                                                                     for z in trunk_state]
                    pert.update(pd)
                info = base_info(sub, pert, seed)
                info['pair_id'] = i
                info['t_branch'] = kb * dt
                if sub == 'branch_stab':
                    pol = Policy('lqr', np.random.RandomState(seed + 7), model,
                                 {'K': gains[lid], 'noise': noise})
                    info['lqr_id'], info['noise_std'] = lid, noise
                else:
                    pol = Policy('destab', rng, model, {'k': kdes, 'phi': phi, 'w_em': w_em})
                    info['k_destab'], info['phi_destab'] = kdes, phi
                done_k = dk
                if dk is None:
                    up, done_k = run_segment(be, model, rec, pol, kb, n_steps, pert, u_prev, n_steps)
                path = os.path.join(DATASET_DIR, names[j])
                K, nv, nd = finish(model, rec, done_k, info, path)
                write_index(fidx, names[j], sub, info, K, nv, nd)
        else:
            typ = kind
            info = base_info(typ, pert, seed)
            if kind == 'proper':
                lid = i % len(gains)
                noise = rng.uniform(*LQR_NOISE)
                pol = Policy('lqr', rng, model, {'K': gains[lid], 'noise': noise})
                info['lqr_id'], info['noise_std'] = lid, noise
            elif kind == 'free':
                pol = Policy('zero', rng, model, {})
            else:
                pol = random_policy(rng, model)
            up, done_k = run_segment(be, model, rec, pol, 0, n_steps, pert, 0.0, n_steps)
            path = os.path.join(DATASET_DIR, names[0])
            K, nv, nd = finish(model, rec, done_k, info, path)
            write_index(fidx, names[0], typ, info, K, nv, nd)
        fidx.flush()
        ep += n_eps
        print('episodes done: %d' % ep)
    fidx.close()
    print('dataset written to %s' % DATASET_DIR)


def write_index(fh, name, typ, info, K, nv, nd):
    fh.write('%s,%s,%d,%s,%.5f,%.4f,%.4f,%d,%.5f,%.3f,%d,%d,%d\n'
             % (name, typ, info['pair_id'], 'pref' if info['pert_type'] == 0 else 'vref',
                info['pert_amp'], info['pert_dur'], info['t_branch'], info['lqr_id'],
                info['noise_std'], info['k_destab'], K, nv, nd))


def write_meta(model, gains, phi, w_em, n_steps, use_model):
    path = os.path.join(DATASET_DIR, 'dataset_meta.txt')
    with open(path, 'w') as fh:
        fh.write('backend: %s\n' % ('python model' if use_model else 'PSS/E 33'))
        fh.write('state order: %s\n' % ', '.join(STATE_NAMES))
        fh.write('raw PSS/E order: %s\n' % ', '.join(RAW_NAMES))
        fh.write('info fields: %s\n' % ', '.join(INFO_FIELDS))
        fh.write('type codes: %s\n' % TYPE_CODES)
        fh.write('control step: %.6f s, steps per episode: %d\n'
                 % (model.p['delt'] * model.p['steps_per_ctrl'], n_steps))
        fh.write('u_max: %g (machine base), ALPHA: %g, perturbation mode: %s\n'
                 % (model.p['umax'], ALPHA, PERTURB_MODE))
        # [ADDED 2026-11-30 b] record the GREF scaling used by the PSS/E back end
        fh.write('PSS/E GREF increment = R * u = %g * u (u, P_ref pulses in pu power)\n'
                 % model.gref_from_pu(1.0))
        fh.write('x*: %s\n' % ', '.join('%.6f' % v for v in model.x_star))
        fh.write('Vref: %.6f, Pref: %.4f\n' % (model.Vref, model.Pref))
        fh.write('reference Lyapunov scale: %s\n' % model.DEFAULT_SCALE)
        for j, (wq, K) in enumerate(zip(LQR_WEIGHTS, gains)):
            fh.write('LQR %d weights %s: K = %s\n' % (j, wq, ', '.join('%.5g' % v for v in K)))
        fh.write('destabilizing feedback: phi = %.4f rad, w_em = %.4f rad/s\n' % (phi, w_em))
        fh.write('PSS/E map: %s\n' % model.psse_map())
        fh.write('model parameters: %s\n' % sorted(model.p.items()))


if __name__ == '__main__':
    main()
