# -*- coding: utf-8 -*-
"""Recomputes the tables of the article. Needs plant_growth_scheme.py in the same folder."""
import numpy as np
from numba import njit
import plant_growth_scheme as S
from plant_growth_scheme import run, law, mesh, P0


def apex_value(o, s):
    """C_L of the scheme at times s: value at the end of the step containing s (Section 'Convergence')."""
    return o[np.minimum(np.searchsorted(o[:, 0], s), len(o) - 1), 3]


def table_errors(T=4000.0, ds=0.01):
    """Errors on [0,T]. Reference N=1600, tau=0.00125; C_L is compared at the midpoints of cells of size ds."""
    s = np.arange(ds / 2, T, ds)
    ref = run(T + 1, N=1600, tau_max=.00125, tau_min=.00125, every=ds)
    cr = apex_value(ref, s); prev = None
    for N, tau in ((50, .16), (100, .08), (200, .04), (400, .02)):
        o = run(T + 1, N=N, tau_max=tau, tau_min=tau, every=tau / 2)
        EL = np.abs(np.interp(s, o[:, 0], o[:, 1]) - np.interp(s, ref[:, 0], ref[:, 1])).max()
        EC = np.sqrt(np.mean((apex_value(o, s) - cr)**2))
        order = '' if prev is None else 'orders %.2f %.2f' % (np.log2(prev[0] / EL), np.log2(prev[1] / EC))
        print('N=%d tau=%g  E_L=%.6f  E_C=%.6f  %s' % (N, tau, EL, EC, order), flush=True); prev = (EL, EC)


@njit(cache=True)
def solve_fixed(xi, T, tau, euler, d, sigma, h, g0, gamma, f0, Rf, Rg, L0, R0):
    """Implicit diffusion, constant step; exact (euler=False) or semi-implicit Euler step for R."""
    N = xi.size - 1; D = np.zeros(N + 1); m = np.zeros(N + 1)
    for i in range(1, N + 1): D[i] = xi[i] - xi[i-1]
    for i in range(1, N): m[i] = 0.5 * (D[i] + D[i+1])
    m[N] = 0.5 * D[N]
    v = np.zeros(N + 1); P = np.zeros(N + 1); Z = np.zeros(N + 1); L = L0; u = np.log(R0)
    for n in range(int(round(T / tau))):
        R = np.exp(u); low = u <= np.log(Rg); F = f0 if R > Rf else 0.0; G = gamma * R if low else g0
        r = d * tau / L**2
        for i in range(1, N + 1):
            lo = r / (m[i] * D[i]) + F * tau / L * (1 - xi[i]) / D[i]
            up = r / (m[i] * D[i+1]) if i < N else 0.0
            ro = G * tau / (L * m[i]) if i == N else 0.0
            piv = 1 + lo + up + ro - lo * P[i-1]; P[i] = up / piv; Z[i] = (v[i] + ro + lo * Z[i-1]) / piv
        v[N] = Z[N]
        for i in range(N - 1, 0, -1): v[i] = Z[i] + P[i] * v[i+1]
        c = 1 - v[N]
        if euler:
            if low: u += np.log((1 + tau*gamma*c/h) / (1 + sigma*tau/h))
            else: u = np.log((R + tau*g0*c/h) / (1 + sigma*tau/h))
        elif low: u += tau * (gamma*c - sigma) / h
        else:
            a = np.exp(-sigma*tau/h); u = np.log(a*R + (1 - a)*g0*c/sigma)
        L += tau * F
    return L


def table_isolate(T=2.5e5):
    p = tuple(P0[k] for k in ('d', 'sigma', 'h', 'g0', 'gamma', 'f0', 'Rf', 'Rg', 'L0', 'R0'))
    for tau in (.4, .2, .1, .05, .025):
        a, b = (solve_fixed(mesh(200, 5.), T, tau, e, *p) for e in (False, True))
        print('tau=%g  exact %.3f  Euler %.3f  prediction %.2f' % (tau, a, b, 19.2*(1 + 9*tau)**(-2/3)), flush=True)


def table_threshold():
    """Final length for several values of R_f (N=300)."""
    for h in (1e-3, 2.5e-4):
        print('h=%g' % h, [(r, round(run(1e7, N=300, every=500., h=h, Rf=r)[-1, 1], 2))
                           for r in (.01, .02, .04, .06, .08, .095)], flush=True)


def table_asymptotic():
    """Computed final length and formula. N=700, reduced steps."""
    for h, kw in ((4e-3, {}), (1e-3, {}), (2.5e-4, {}), (6.25e-5, {}), (2.5e-4, {'Rf': .04}), (2.5e-4, {'Rg': .15}),
                  (2.5e-4, {'g0': .04}), (2.5e-4, {'gamma': .03}), (2.5e-4, {'f0': .0062})):
        L = run(1e7, N=700, q=7.5, tau_max=.0625, tau_min=.0025, every=2000., h=h, **kw)[-1, 1]
        print('h=%g %s  computed %.2f  formula %.2f' % (h, kw, L, law(h=h, **kw)), flush=True)


def table_spectrum(d=1e-3, s=9e-3, L=2., c=.5, N=400):
    from scipy.optimize import brentq
    a = d*(1 - c)/(L*c)
    Q = lambda w: d/L*np.sqrt(1j*w*L*L/d)/np.tanh(np.sqrt(1j*w*L*L/d))
    w = brentq(lambda w: .5*s*abs(Q(w))**2 - .5*s*a*Q(w).real - a*a*s, 1e-9, 1e2)
    hc = a*1.5*s*Q(w).imag/(w*abs(Q(w) + a)**2); print('omega_c=%.6g h_c=%.6g' % (w, hc))
    for e, h in ((1, 1e-3), (1, 10), (1.5, .9*hc), (1.5, 1.1*hc), (2.2, 1), (2.2, 100)):
        dx = L/N; k = d/dx**2; M = np.zeros((N + 1, N + 1))
        for i in range(N - 1):
            M[i, i] = -2*k; M[i, i+1] = k
            if i: M[i, i-1] = k
        M[N-1, N-2] = 2*k; M[N-1, N-1] = -2*k - 2*a/dx; M[N-1, N] = -2*s*e/dx
        M[N, N-1] = a/h; M[N, N] = s*(e - 1)/h
        print('e=%g h=%.4g  max Re = %.3e' % (e, h, np.linalg.eigvals(M).real.max()))


if __name__ == '__main__':
    table_errors(); table_isolate(); table_threshold(); table_spectrum()
    table_asymptotic()          # long: may take up to an hour
