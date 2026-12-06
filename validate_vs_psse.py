# -*- coding: utf-8 -*-
"""
validate_vs_psse.py  --  Step 3 of the RL-Based Geometric Control project

Validation case (D45): +0.05 pu (machine base) P_ref step applied with
psspy.increment_gref, 10 s of response, PSS/E vs smib_model.py.

Two modes
    python validate_vs_psse.py --psse      (PSS/E 33, Python 2.7)
        Runs the case built by build_smib_case.py, applies the step,
        reads all model states every control step (4 half-cycles) and
        output channels every half-cycle, writes
            psse_states.csv   time + raw PSS/E states (GEN, EXC, GOV)
            psse_channels.csv time + ANGLE, SPEED, PELEC, QELEC, ETERM, EFD, PMECH
            psse_index.txt    STATE start indices of GEN, EXC, GOV

    python validate_vs_psse.py --compare   (Python 3, NumPy + matplotlib)
        Simulates the same step with smib_model.py, matches PSS/E states to
        model states at t = 0, compares trajectories and writes
            validation_report.txt
            validation_plots.png

Unit assumptions for the PSS/E channels (checked in the report):
    ANGLE deg, SPEED pu deviation, PELEC/QELEC pu on the system base,
    ETERM pu, EFD pu, PMECH pu on the machine base.
"""
from __future__ import division, print_function

import os
import sys
import math

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from smib_model import SMIBModel, STATE_NAMES, IDX   # noqa: E402

# ======================================================================
# [REVISED 2026-11-30] USER SETTINGS -- edit here
# Model parameters are set at the top of smib_model.py.
# ======================================================================
PSSE_PATH = r'C:\Program Files (x86)\PTI\PSSE33\PSSBIN'   # adjust if needed
SAV_FILE = os.path.join(HERE, 'smib_cnv.sav')
SNP_FILE = os.path.join(HERE, 'smib.snp')
OUT_FILE = os.path.join(HERE, 'validation.out')
STATES_CSV = os.path.join(HERE, 'psse_states.csv')
CHANNELS_CSV = os.path.join(HERE, 'psse_channels.csv')
INDEX_TXT = os.path.join(HERE, 'psse_index.txt')
REPORT_TXT = os.path.join(HERE, 'validation_report.txt')
PLOT_PNG = os.path.join(HERE, 'validation_plots.png')

GEN_BUS, GEN_ID = 1, '1'
T_STEP = 1.0            # s, time of the P_ref step
T_END = T_STEP + 10.0   # s, 10 s of response
DPREF = 0.05            # pu on the machine base
N_GEN, N_EXC, N_GOV = 6, 4, 2   # number of PSS/E states read per model

CHANNEL_NAMES = ['ANGLE', 'PELEC', 'QELEC', 'ETERM', 'EFD', 'PMECH', 'SPEED']
CHANNEL_CODES = [1, 2, 3, 4, 5, 6, 7]   # machine_array_channel quantity codes
# ======================================================================
# end of user settings
# ======================================================================


# ======================================================================
# PSS/E mode (Python 2.7)
# ======================================================================
def run_psse():
    if PSSE_PATH not in sys.path:
        sys.path.append(PSSE_PATH)
    os.environ['PATH'] = PSSE_PATH + ';' + os.environ.get('PATH', '')
    import psspy
    import redirect
    import dyntools
    redirect.psse2py()
    psspy.psseinit(50)
    _i = psspy.getdefaultint()
    _f = psspy.getdefaultreal()

    model = SMIBModel()
    delt = model.p['delt']
    ctrl_dt = delt * model.p['steps_per_ctrl']

    psspy.case(SAV_FILE)
    psspy.rstr(SNP_FILE)
    psspy.dynamics_solution_param_2([_i] * 8, [_f, _f, delt, _f, _f, _f, _f, _f])

    for code in CHANNEL_CODES:
        psspy.machine_array_channel([-1, code, GEN_BUS], GEN_ID, '')

    ierr, k_gen = psspy.mdlind(GEN_BUS, GEN_ID, 'GEN', 'STATE')
    ierr, k_exc = psspy.mdlind(GEN_BUS, GEN_ID, 'EXC', 'STATE')
    ierr, k_gov = psspy.mdlind(GEN_BUS, GEN_ID, 'GOV', 'STATE')
    with open(INDEX_TXT, 'w') as fh:
        fh.write('GEN %d\nEXC %d\nGOV %d\n' % (k_gen, k_exc, k_gov))

    ierr = psspy.strt(0, OUT_FILE)
    if ierr != 0:
        raise RuntimeError('strt failed (ierr = %d); check initial conditions' % ierr)

    index = ([('GEN', k_gen + j) for j in range(N_GEN)] +
             [('EXC', k_exc + j) for j in range(N_EXC)] +
             [('GOV', k_gov + j) for j in range(N_GOV)])
    header = ['t'] + ['%s_%d' % (m, k - {'GEN': k_gen, 'EXC': k_exc, 'GOV': k_gov}[m])
                      for m, k in index]

    def read_states():
        vals = []
        for _, k in index:
            ierr, v = psspy.dsrval('STATE', k)
            vals.append(v)
        return vals

    rows = [[0.0] + read_states()]
    t = 0.0
    stepped = False
    n_ctrl = int(round(T_END / ctrl_dt))
    for n in range(1, n_ctrl + 1):
        t_next = n * ctrl_dt
        if not stepped and t_next > T_STEP + 1e-9:
            # advance exactly to the step time, apply the step, continue
            psspy.run(0, T_STEP, 0, 1, 0)
            psspy.increment_gref(GEN_BUS, GEN_ID, DPREF)
            stepped = True
        psspy.run(0, t_next, 0, 1, 0)
        rows.append([t_next] + read_states())

    with open(STATES_CSV, 'w') as fh:
        fh.write(','.join(header) + '\n')
        for r in rows:
            fh.write(','.join('%.10g' % v for v in r) + '\n')

    # channels from the .out file
    chnf = dyntools.CHNF(OUT_FILE)
    sh_ttl, ch_id, ch_data = chnf.get_data()
    keys = sorted(k for k in ch_data.keys() if k != 'time')
    with open(CHANNELS_CSV, 'w') as fh:
        fh.write('t,' + ','.join(CHANNEL_NAMES) + '\n')
        for i, tt in enumerate(ch_data['time']):
            fh.write('%.10g,' % tt + ','.join('%.10g' % ch_data[k][i] for k in keys) + '\n')
    print('written: %s, %s, %s' % (STATES_CSV, CHANNELS_CSV, INDEX_TXT))
    print('channel order in file: %s' % ', '.join(ch_id[k] for k in keys))


# ======================================================================
# comparison mode (Python 3)
# ======================================================================
def read_csv(path):
    import numpy as np
    with open(path) as fh:
        header = fh.readline().strip().split(',')
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return header, data


def python_trajectory(model, t_grid):
    """Simulate the step with RK4 (h = DELT/4) and sample on t_grid."""
    import numpy as np

    def u_func(t, x):
        return DPREF if t >= T_STEP - 1e-12 else 0.0

    h = model.p['delt'] / 4.0
    t, X, U = model.simulate(T_END, u_func, h=h)
    Xi = np.column_stack([np.interp(t_grid, t, X[:, k]) for k in range(X.shape[1])])
    return Xi


def python_outputs(model, X):
    import numpy as np
    out = {k: [] for k in CHANNEL_NAMES}
    for x in X:
        nw = model.network(x)
        out['ANGLE'].append(math.degrees(x[0]))
        out['SPEED'].append(x[1] - 1.0)
        out['PELEC'].append(nw['Pe'])
        out['QELEC'].append(nw['Qe'])
        out['ETERM'].append(nw['Vt'])
        out['EFD'].append(x[7])
        out['PMECH'].append(model.pmech_machine(x))
    return {k: np.array(v) for k, v in out.items()}


def match_states(model, header, row0):
    """Match PSS/E states at t = 0 to model states (value and sign)."""
    x0 = model.x_star
    lines, mapping = [], {}
    # expected offsets (smib_model.PSSE_MAP) are tried first
    for mdl, entries in model.PSSE_MAP.items():
        for name, off, sign in entries:
            col = '%s_%d' % (mdl, off)
            if col not in header:
                continue
            v = row0[header.index(col)]
            target = x0[IDX[name]]
            if name == 'w':
                target = 0.0           # PSS/E stores the speed deviation
            err = abs(sign * v - target)
            ok = err < 1e-3 * max(1.0, abs(target))
            # if the expected sign fails, try the opposite sign
            if not ok and abs(-sign * v - target) < 1e-3 * max(1.0, abs(target)):
                sign, ok, err = -sign, True, abs(-sign * v - target)
            mapping[name] = (col, sign, ok)
            lines.append('  %-6s <- %-6s sign %+d  PSS/E %+.6f  model %+.6f  %s'
                         % (name, col, int(sign), v, target, 'OK' if ok else 'MISMATCH'))
    # any PSS/E state not used: report its value and the closest model state
    used = set(m[0] for m in mapping.values())
    for j, col in enumerate(header[1:], start=1):
        if col in used:
            continue
        v = row0[j]
        if col == 'EXC_0':
            lines.append('  unused %-6s = %+.6f  (IEEET1 voltage transducer; equals Vt = %.6f when TR = 0)'
                         % (col, v, model.p['Vt0']))
            continue
        best = min(STATE_NAMES, key=lambda nm: min(abs(v - x0[IDX[nm]]), abs(v + x0[IDX[nm]])))
        lines.append('  unused %-6s = %+.6f  (closest model state: %s = %+.6f)'
                     % (col, v, best, x0[IDX[best]]))
    return mapping, lines


def compare():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model = SMIBModel()
    rep = ['Validation: +%.3f pu P_ref step at t = %.2f s, %.1f s response'
           % (DPREF, T_STEP, T_END - T_STEP), '', model.summary(), '']

    # ---------------- channels ----------------
    ch_head, ch = read_csv(CHANNELS_CSV)
    t_ch = ch[:, 0]
    mask = t_ch >= -1e-9
    t_ch, ch = t_ch[mask], ch[mask]
    Xp = python_trajectory(model, t_ch)
    py = python_outputs(model, Xp)

    rep.append('Output channels (PSS/E vs Python, after the step):')
    rep.append('  %-6s %12s %12s %12s %12s' % ('name', 'PSS/E t=0', 'model t=0', 'max |err|', 'rms err'))
    after = t_ch >= T_STEP
    fig, axes = plt.subplots(4, 2, figsize=(11, 11))
    axes = axes.ravel()
    for k, name in enumerate(CHANNEL_NAMES):
        ps = ch[:, ch_head.index(name)] if name in ch_head else ch[:, 1 + k]
        pm = py[name]
        err = ps - pm
        rep.append('  %-6s %12.6f %12.6f %12.3e %12.3e'
                   % (name, ps[0], pm[0], np.max(np.abs(err[after])),
                      math.sqrt(np.mean(err[after] ** 2))))
        ax = axes[k]
        ax.plot(t_ch, ps, label='PSS/E', lw=1.6)
        ax.plot(t_ch, pm, '--', label='Python model', lw=1.2)
        ax.set_title(name)
        ax.set_xlabel('t [s]')
        ax.grid(True, alpha=0.3)
        if k == 0:
            ax.legend()
    axes[-1].axis('off')
    fig.tight_layout()
    fig.savefig(PLOT_PNG, dpi=130)
    rep.append('')
    rep.append('Unit check at t = 0 (ratio PSS/E / model; 1.0 expected, 10 or 0.1 means a base mismatch):')
    for name in ['PELEC', 'QELEC', 'PMECH']:
        ps0 = ch[0, ch_head.index(name)]
        pm0 = py[name][0]
        rep.append('  %-6s ratio %.4f' % (name, ps0 / pm0 if pm0 != 0 else float('nan')))

    # ---------------- states ----------------
    if os.path.exists(STATES_CSV):
        st_head, st = read_csv(STATES_CSV)
        rep.append('')
        rep.append('State mapping at t = 0 (PSS/E state -> model state):')
        mapping, lines = match_states(model, st_head, st[0])
        rep.extend(lines)
        Xs = python_trajectory(model, st[:, 0])
        rep.append('')
        rep.append('State trajectories (mapped states, after the step):')
        rep.append('  %-6s %12s %12s' % ('state', 'max |err|', 'rms err'))
        aft = st[:, 0] >= T_STEP
        for name in STATE_NAMES:
            if name not in mapping:
                continue
            col, sign, ok = mapping[name]
            ps = sign * st[:, st_head.index(col)]
            pm = Xs[:, IDX[name]] - (1.0 if name == 'w' else 0.0)
            e = ps - pm
            rep.append('  %-6s %12.3e %12.3e%s' % (name, np.max(np.abs(e[aft])),
                                                   math.sqrt(np.mean(e[aft] ** 2)),
                                                   '' if ok else '   (mapping not confirmed)'))

    text = '\n'.join(rep)
    with open(REPORT_TXT, 'w') as fh:
        fh.write(text + '\n')
    print(text)
    print('\nwritten: %s, %s' % (REPORT_TXT, PLOT_PNG))


# ----------------------------------------------------------------------
if __name__ == '__main__':
    if '--psse' in sys.argv:
        run_psse()
    elif '--compare' in sys.argv:
        compare()
    else:
        print(__doc__)
