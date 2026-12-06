# -*- coding: utf-8 -*-
"""
build_smib_case.py  --  Step 2 of the RL-Based Geometric Control project

Builds the SMIB case for PSS/E 33 from the same parameters as smib_model.py:

    Bus 1 (type 2): generator, 750 MW, V = 1.0475
                    GENROU + IEEET1 + TGOV1, MBASE 1000, ZSORCE = 0 + j0.08
    Bus 2 (type 3): infinite bus, V = 1.0 / 0 deg
                    GENCLS H = 0, D = 0, MBASE 100000, ZSORCE = j0.01
    Line 1-2      : R = 0, X = 0.05 (100 MVA), B = 0

What it does
    1. Writes smib.raw (PSS/E v33 RAW) and smib.dyr (dynamic data).
       This part needs no PSS/E and also runs under Python 3.
    2. If psspy is available (PSS/E 33, Python 2.7):
       reads the RAW file, solves the load flow, converts generators,
       reads the DYR file, initializes, and saves smib_cnv.sav / smib.snp.
       It then compares the load-flow result with smib_model.py.

Usage (PSS/E 33 Python 2.7 shell or command line):
    python build_smib_case.py
"""
from __future__ import division, print_function

import os
import sys
import math
import psspy

# ======================================================================
# [REVISED 2026-11-30] USER SETTINGS -- edit here
# Model parameters (machine, exciter, governor, network, operating point)
# are set at the top of smib_model.py.
# ======================================================================
PSSE_PATH = r'C:\Program Files (x86)\PTI\PSSE33\PSSBIN'   # adjust if needed
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_FILE = os.path.join(OUT_DIR, 'smib.raw')
DYR_FILE = os.path.join(OUT_DIR, 'smib.dyr')
SAV_FILE = os.path.join(OUT_DIR, 'smib_cnv.sav')
SNP_FILE = os.path.join(OUT_DIR, 'smib.snp')

# First version: no hard limits. PSS/E has no switch for this, so the
# limits are written wide enough never to bind.
WIDE_LIMIT = 99.0

INF_MBASE = 100000.0
INF_ZX = 0.01            # on INF_MBASE -> 1e-5 pu on 100 MVA
# ======================================================================
# end of user settings
# ======================================================================

from smib_model import SMIBModel   # [REVISED 2026-11-30] moved below the settings block


# ----------------------------------------------------------------------
# file writers (no PSS/E needed)
# ----------------------------------------------------------------------
def write_raw(model, path):
    p = model.p
    gen_mvar_lim = 9999.0
    lines = []
    lines.append('0, %.2f, 33, 0, 1, %.2f     / PSS/E-33 RAW, SMIB for RL-based control'
                 % (p['sbase'], p['fbase']))
    lines.append('SMIB: GENROU + IEEET1 + TGOV1, %.0f MW' % p['P_MW'])
    lines.append('Line Xe = %.4f pu on %.0f MVA, infinite bus GENCLS H = 0' % (p['Xe'], p['sbase']))
    # bus data: I, NAME, BASKV, IDE, AREA, ZONE, OWNER, VM, VA, NVHI, NVLO, EVHI, EVLO
    lines.append("     1,'GEN1        ', %.4f,2,   1,   1,   1,%.5f,   0.0000,1.10000,0.90000,1.10000,0.90000"
                 % (p['vbase_kv'], p['Vt0']))
    lines.append("     2,'INFBUS      ', %.4f,3,   1,   1,   1,%.5f,   0.0000,1.10000,0.90000,1.10000,0.90000"
                 % (p['vbase_kv'], p['Vinf']))
    lines.append('0 / END OF BUS DATA, BEGIN LOAD DATA')
    lines.append('0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA')
    lines.append('0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA')
    # generator: I,ID,PG,QG,QT,QB,VS,IREG,MBASE,ZR,ZX,RT,XT,GTAP,STAT,RMPCT,PT,PB,O1,F1,...,O4,F4,WMOD,WPF
    lines.append("     1,'1', %.3f, 0.000, %.1f, %.1f,%.5f,     0, %.3f, 0.00000E+0, %.5E, 0.00000E+0, 0.00000E+0,1.00000,1, 100.0, %.3f, %.3f,   1,1.0000,   0,1.0000,   0,1.0000,   0,1.0000,0, 1.0000"
                 % (p['P_MW'], gen_mvar_lim, -gen_mvar_lim, p['Vt0'], p['mbase'], p['Xpp'],
                    1.5 * p['mbase'], -1.5 * p['mbase']))
    lines.append("     2,'1', %.3f, 0.000, %.1f, %.1f,%.5f,     0, %.3f, 0.00000E+0, %.5E, 0.00000E+0, 0.00000E+0,1.00000,1, 100.0, %.3f, %.3f,   1,1.0000,   0,1.0000,   0,1.0000,   0,1.0000,0, 1.0000"
                 % (-p['P_MW'], 99999.0, -99999.0, p['Vinf'], INF_MBASE, INF_ZX, 99999.0, -99999.0))
    lines.append('0 / END OF GENERATOR DATA, BEGIN BRANCH DATA')
    # branch: I,J,CKT,R,X,B,RATEA,RATEB,RATEC,GI,BI,GJ,BJ,ST,MET,LEN,O1,F1,...,O4,F4
    lines.append("     1,     2,'1 ', %.5E, %.5E, 0.00000, 0.00, 0.00, 0.00, 0.00000, 0.00000, 0.00000, 0.00000,1,1, 0.00,   1,1.0000"
                 % (p['Re'], p['Xe']))
    for sect in ['BRANCH DATA, BEGIN TRANSFORMER DATA',
                 'TRANSFORMER DATA, BEGIN AREA DATA',
                 'AREA DATA, BEGIN TWO-TERMINAL DC DATA',
                 'TWO-TERMINAL DC DATA, BEGIN VSC DC LINE DATA',
                 'VSC DC LINE DATA, BEGIN IMPEDANCE CORRECTION DATA',
                 'IMPEDANCE CORRECTION DATA, BEGIN MULTI-TERMINAL DC DATA',
                 'MULTI-TERMINAL DC DATA, BEGIN MULTI-SECTION LINE DATA',
                 'MULTI-SECTION LINE DATA, BEGIN ZONE DATA',
                 'ZONE DATA, BEGIN INTER-AREA TRANSFER DATA',
                 'INTER-AREA TRANSFER DATA, BEGIN OWNER DATA',
                 'OWNER DATA, BEGIN FACTS DEVICE DATA',
                 'FACTS DEVICE DATA, BEGIN SWITCHED SHUNT DATA',
                 'SWITCHED SHUNT DATA, BEGIN GNE DATA',
                 'GNE DATA, BEGIN INDUCTION MACHINE DATA',
                 'INDUCTION MACHINE DATA']:
        lines.append('0 / END OF ' + sect)
    lines.append('Q')
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    return path


def write_dyr(model, path):
    p = model.p
    use_lim = p['use_limits']
    vrmax = p['VRMAX'] if use_lim else WIDE_LIMIT
    vrmin = p['VRMIN'] if use_lim else -WIDE_LIMIT
    vmax = p['VMAX'] if use_lim else WIDE_LIMIT
    vmin = p['VMIN'] if use_lim else -WIDE_LIMIT
    lines = []
    # GENROU: T'do T''do T'qo T''qo H D Xd Xq X'd X'q X''d Xl S(1.0) S(1.2)
    lines.append("     1 'GENROU' 1  %g %g %g %g %g %g %g %g %g %g %g %g %g %g /"
                 % (p['Tdo'], p['Tddo'], p['Tqo'], p['Tqqo'], p['H'], p['D'],
                    p['Xd'], p['Xq'], p['Xdp'], p['Xqp'], p['Xpp'], p['Xl'],
                    p['S10'], p['S12']))
    # IEEET1: TR KA TA VRMAX VRMIN KE TE KF TF SWITCH E1 SE(E1) E2 SE(E2)
    lines.append("     1 'IEEET1' 1  %g %g %g %g %g %g %g %g %g %g %g %g %g %g /"
                 % (p['TR'], p['KA'], p['TA'], vrmax, vrmin, p['KE'], p['TE'],
                    p['KF'], p['TF'], p['SWITCH'], p['E1'], p['SE1'], p['E2'], p['SE2']))
    # TGOV1: R T1 VMAX VMIN T2 T3 Dt
    lines.append("     1 'TGOV1' 1  %g %g %g %g %g %g %g /"
                 % (p['R'], p['T1'], vmax, vmin, p['T2'], p['T3'], p['Dt']))
    # infinite bus
    lines.append("     2 'GENCLS' 1  0.0 0.0 /")
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    return path


# ----------------------------------------------------------------------
# PSS/E part (Python 2.7, PSS/E 33)
# ----------------------------------------------------------------------
def init_psse():
    if PSSE_PATH not in sys.path:
        sys.path.append(PSSE_PATH)
    os.environ['PATH'] = PSSE_PATH + ';' + os.environ.get('PATH', '')
    import psspy          # noqa
    import redirect       # noqa
    redirect.psse2py()
    psspy.psseinit(50)
    return psspy


def build_in_psse(model):
    psspy = init_psse()
    _i = psspy.getdefaultint()
    _f = psspy.getdefaultreal()

    ierr = psspy.read(0, RAW_FILE)
    check(ierr, 'read RAW')

    # load flow: full Newton, flat start off, var limits ignored (generator holds Vt)
    ierr = psspy.fnsl([0, 0, 0, 1, 1, 0, 99, 0])
    check(ierr, 'fnsl')
    ival = psspy.solved()
    print('load flow solved flag (0 = converged): %d' % ival)

    report_loadflow(psspy, model)

    # convert generators and (no) loads, factorize
    check(psspy.cong(0), 'cong')
    for opt in (1, 2, 3):
        psspy.conl(0, 1, opt, [0, 0], [100.0, 0.0, 0.0, 100.0])
    check(psspy.ordr(0), 'ordr')
    check(psspy.fact(), 'fact')
    check(psspy.tysl(0), 'tysl')
    check(psspy.save(SAV_FILE), 'save')

    # dynamics
    check(psspy.dyre_new([1, 1, 1, 1], DYR_FILE, '', '', ''), 'dyre_new')
    # realar(3) = DELT in PSS/E 33 (realar = ACCEL, TOL, DELT, FRQFLT, ...)
    psspy.dynamics_solution_param_2([_i] * 8, [_f, _f, model.p['delt'], _f, _f, _f, _f, _f])
    check(psspy.snap([-1, -1, -1, -1, -1], SNP_FILE), 'snap')
    print('saved: %s, %s' % (SAV_FILE, SNP_FILE))


def report_loadflow(psspy, model):
    ierr, v1 = psspy.busdat(1, 'PU')
    ierr, a1 = psspy.busdat(1, 'ANGLED')
    ierr, p1 = psspy.macdat(1, '1', 'P')
    ierr, q1 = psspy.macdat(1, '1', 'Q')
    ierr, p2 = psspy.macdat(2, '1', 'P')
    ierr, q2 = psspy.macdat(2, '1', 'Q')
    print('\nLoad flow vs smib_model.py')
    print('  Bus 1 |V|      PSS/E %.5f   model %.5f' % (v1, model.p['Vt0']))
    print('  Bus 1 angle    PSS/E %.4f deg model %.4f deg' % (a1, math.degrees(model.op['theta_t'])))
    print('  Gen 1 P, Q     PSS/E %.3f, %.3f MW/Mvar   model %.3f, %.3f'
          % (p1, q1, model.p['P_MW'], model.op['Q'] * model.p['sbase']))
    print('  Inf bus P, Q   PSS/E %.3f, %.3f' % (p2, q2))


def check(ierr, what):
    if ierr not in (0, None):
        raise RuntimeError('%s failed, ierr = %s' % (what, ierr))


# ----------------------------------------------------------------------
if __name__ == '__main__':
    m = SMIBModel()
    write_raw(m, RAW_FILE)
    write_dyr(m, DYR_FILE)
    print('written: %s, %s' % (RAW_FILE, DYR_FILE))
    if not m.p['use_limits']:
        print('first version: VRMAX/VRMIN and VMAX/VMIN written as +-%g (limits never bind)' % WIDE_LIMIT)
    try:
        build_in_psse(m)
    except ImportError:
        print('psspy not available: only RAW/DYR files were written.')
