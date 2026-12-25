# -*- coding: utf-8 -*-
"""
Free boundary model of plant growth: convergent scheme and figures of the article.
Requires numpy, scipy, matplotlib, numba (all available with Anaconda).
"""
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import brentq
from scipy.special import erf, erfcx

P0 = dict(d=1e-3, sigma=9e-3, h=1e-3, g0=1e-2, gamma=1.8e-2, f0=3.1e-3,
          Rf=0.08, Rg=0.1, L0=0.1, R0=1.0)


def mesh(N, q):
    """N+1 nodes on [0,1], geometrically refined towards the apex (q=0: uniform)."""
    a = np.arange(N + 1) / N
    return a if q == 0 else 1 - np.expm1(q * (1 - a)) / np.expm1(q)


@njit(cache=True)
def solve(xi, T, tau_max, tau_min, every, certify, d, sigma, h, g0, gamma, f0, Rf, Rg,
          L0, R0):
    """Rows (t, L, ln R, C_L, W, w): W is the Lyapunov functional W_L(C,R), w the arrest threshold w(L).
    certify=True : stop only when W < w and R < Rf, so that growth can never resume (permanent arrest theorem);
    certify=False: stop after a rest of 5000 time units with ln R > -12."""
    N = xi.size - 1
    D = np.zeros(N + 1); m = np.zeros(N + 1)
    for i in range(1, N + 1): D[i] = xi[i] - xi[i-1]
    for i in range(1, N): m[i] = 0.5 * (D[i] + D[i+1])
    m[N] = 0.5 * D[N]
    v = np.zeros(N + 1); P = np.zeros(N + 1); S = np.zeros(N + 1)
    L, u, t, k, nxt, lg = L0, np.log(R0), 0.0, 0, 0.0, np.log(Rg)
    cap = int(T / every) + 3; out = np.zeros((cap, 6)); c = 1.0; quiet = 0.0
    Ls = d / (sigma * Rf) * (1 - sigma / gamma)
    while True:
        if t >= nxt and k < cap:
            W = np.nan; w = np.nan
            if L > Ls and np.exp(u) <= Rf:
                Rs = d / (sigma * L) * (1 - sigma / gamma); K = sigma * h / gamma
                W = K * (np.exp(u) - Rs - Rs * (u - np.log(Rs)))
                w = K * (Rf - Rs - Rs * np.log(Rf / Rs))
                for i in range(1, N + 1):
                    W += 0.5 * L * m[i] * (v[i] - (1 - sigma / gamma) * xi[i])**2
            out[k] = np.array([t, L, u, c, W, w]); k += 1; nxt += every
            if certify and W < w: break
        if t >= T or (quiet > 5000.0 and not certify): break
        R = np.exp(u); low = u <= lg
        ignition = low and u > -12.0 and quiet < 50.0
        tau = tau_min if ignition else tau_max
        F = f0 if R > Rf else 0.0
        G = gamma * R if low else g0
        quiet = quiet + tau if (u > -12.0 and F == 0.0) else 0.0
        # implicit step for v (tridiagonal, M-matrix)
        r = d * tau / L**2
        for i in range(1, N + 1):
            lo = r / (m[i] * D[i]) + F * tau / L * (1 - xi[i]) / D[i]
            up = r / (m[i] * D[i+1]) if i < N else 0.0
            ro = G * tau / (L * m[i]) if i == N else 0.0
            piv = 1 + lo + up + ro - lo * P[i-1]
            P[i] = up / piv; S[i] = (v[i] + ro + lo * S[i-1]) / piv
        v[N] = S[N]
        for i in range(N - 1, 0, -1): v[i] = S[i] + P[i] * v[i+1]
        c = 1 - v[N]
        # exact integration of the equation for R with frozen C_L
        if low: u += tau * (gamma * c - sigma) / h
        else:
            a = np.exp(-sigma * tau / h); u = np.log(a * R + (1 - a) * g0 * c / sigma)
        L += tau * F; t += tau
    return out[:k]


@njit(cache=True)
def solve_usual(N, T, kappa, every, d, sigma, h, g0, gamma, f0, Rf, Rg, L0, R0):
    """Usual scheme: explicit diffusion, tau = kappa dx^2/d, semi-implicit Euler for R."""
    v = np.ones(N + 1); w = v.copy(); L, u, t, k, nxt = L0, np.log(R0), 0.0, 0, 0.0
    out = np.zeros((int(T / every) + 3, 4)); lg = np.log(Rg)
    while True:
        if t >= nxt and k < out.shape[0]:
            out[k] = np.array([t, L, u, v[N]]); k += 1; nxt += every
        if t >= T: break
        dx = L / N; tau = kappa * dx * dx / d; R = np.exp(u); low = u <= lg
        F = f0 if R > Rf else 0.0; G = gamma * R if low else g0
        for i in range(1, N):
            w[i] = v[i] + kappa * (v[i+1] - 2*v[i] + v[i-1]) - F*(1 - i/N)*tau/dx*(v[i] - v[i-1])
        w[N] = w[N-1] / (1 + dx * G / d); v[:] = w
        if low: u += np.log((1 + tau*gamma*v[N]/h) / (1 + sigma*tau/h))
        else: u = np.log((R + tau*g0*v[N]/h) / (1 + sigma*tau/h))
        L += tau * F; t += tau
    return out[:k]


def run(T, N=200, q=5.0, tau_max=0.25, tau_min=0.01, every=5.0, certify=False, **kw):
    p = {**P0, **kw}; s = min(1.0, p['h'] / 1e-3)
    return solve(mesh(N, q), T, tau_max, tau_min * s, every, certify, p['d'], p['sigma'], p['h'],
                 p['g0'], p['gamma'], p['f0'], p['Rf'], p['Rg'], p['L0'], p['R0'])


def run_usual(T, N, kappa=0.235, every=5.0, **kw):
    p = {**P0, **kw}
    return solve_usual(N, T, kappa, every, p['d'], p['sigma'], p['h'], p['g0'],
                       p['gamma'], p['f0'], p['Rf'], p['Rg'], p['L0'], p['R0'])


def law(**kw):
    """Asymptotic final length for a thin meristem."""
    p = {**P0, **kw}; d, s, h, g0, gam, f0, Rg = (p[k] for k in
        ('d', 'sigma', 'h', 'g0', 'gamma', 'f0', 'Rg'))
    c = s / gam; x = brentq(lambda x: erfcx(x) - gam*Rg/g0, 1e-9, 1e4)
    M = c*d/g0 * (erfcx(x) - 1 + 2*x/np.sqrt(np.pi)); dL = f0*d*x**2/g0**2
    e = brentq(lambda e: np.sqrt(np.pi)*e*erf(e) - (1-c)*dL/M, 1e-9, 50)
    Pi = 2*e/(np.sqrt(np.pi)*erf(e))
    return 1.4603545**2/np.pi*(1-c)*gam**2*M*Pi*(0.608/(gam*s*Rg))**(4/3)*(d/h)**(2/3)


# ---------------------------------------------------------------- figures
BLUE, ORANGE, AQUA, INK, GREY = '#257de0', '#f47230', '#00b894', '#191919', '#666666'
SEQ = ['#9dc8f7', '#519ced', '#1757ac']          # one hue: coarse to fine mesh
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': GREY, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': .6, 'axes.titlesize': 9, 'lines.linewidth': 1.4,
                     'axes.axisbelow': True, 'legend.frameon': False, 'legend.fontsize': 8})


def fig_regimes():
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.3))
    for row, (T, Rg, name) in zip(ax, ((3000, .01, '(a) $R_f>R_g$'), (20000, .1, '(b) $R_f<R_g$'))):
        o = run(T, Rg=Rg, every=T / 6000); t = o[:, 0]
        row[0].plot(t, o[:, 1], color=BLUE); row[0].set_ylabel('$L(t)$')
        row[0].set_title(name, loc='left'); row[0].set_ylim(0)
        row[1].plot(t, o[:, 2] / np.log(10), color=BLUE); row[1].set_ylabel(r'$\log_{10}R(t)$')
        row[2].plot(t, o[:, 3], color=BLUE); row[2].set_ylabel('$C(L(t),t)$'); row[2].set_ylim(0, 1.02)
        for a in row: a.set_xlim(0, T); a.set_xticks(np.linspace(0, T, 3))
        print(name, 'L(T)=%.3f min log10 R=%.0f' % (o[-1, 1], o[:, 2].min() / np.log(10)))
    ax[1, 2].axhline(.5, color=INK, lw=.8, ls='--')
    ax[1, 2].text(20200, .5, r'$\sigma/\gamma$', va='center', color=INK, fontsize=8)
    for a in ax[1]: a.set_xlabel('$t$')
    fig.tight_layout(); fig.savefig('fig_regimes.pdf'); fig.savefig('fig_regimes.png', dpi=130)


def fig_convergence(T=1.5e5):
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
    for N, c in zip((100, 200, 400), SEQ):
        o = run_usual(T, N, every=50); ax[0].plot(o[:, 0] / 1e4, o[:, 1], color=c, label='$N=%d$' % N)
        ax[0].text(15.1, o[-1, 1], '%.1f' % o[-1, 1], va='center', fontsize=8, color=INK)
        o = run(T, N=N, every=50); t = np.append(o[:, 0], T)
        ax[1].plot(t / 1e4, np.append(o[:, 1], o[-1, 1]), color=c, label='$N=%d$' % N,
                   lw={100: 3.4, 200: 2., 400: 1.}[N])
    ax[1].text(15.1, o[-1, 1], '%.1f' % o[-1, 1], va='center', fontsize=8, color=INK)
    ax[0].set_title('(a) semi-implicit Euler step for $R$', loc='left')
    ax[1].set_title('(b) exact integration of $R$', loc='left')
    for a in ax: a.set_xlabel('$t\\ (\\times10^4)$'); a.set_xlim(0, 15); a.set_ylim(0, 21); a.legend(loc='upper left')
    ax[0].set_ylabel('$L(t)$')
    fig.tight_layout(); fig.savefig('fig_convergence.pdf'); fig.savefig('fig_convergence.png', dpi=130)


def fig_law():
    hs = 4e-3 / 2.0**np.arange(0, 7); Lc = []
    for h in hs:
        o = run(1e7, N=500, q=7., tau_max=.125, tau_min=.005, every=2000., h=h)
        Lc.append(o[-1, 1]); print('h=%.3e  L=%.2f  law=%.2f  ratio=%.3f' % (h, Lc[-1], law(h=h), Lc[-1] / law(h=h)), o[-1, 0])
    fig, ax = plt.subplots(figsize=(4.2, 3.2)); x = np.geomspace(hs[-1] * .8, hs[0] * 1.25, 50)
    ax.loglog(x, [law(h=z) for z in x], color=INK, lw=1., ls='--', label='asymptotic formula')
    ax.loglog(hs, Lc, 'o', color=BLUE, ms=6, label='computed')
    ax.set(xlabel='$h$', ylabel=r'$L_\infty$'); ax.legend(); ax.grid(which='minor', visible=False)
    ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(['5', '10', '20', '50', '100']); ax.minorticks_off()
    fig.tight_layout(); fig.savefig('fig_law.pdf'); fig.savefig('fig_law.png', dpi=130)


def fig_lyapunov():
    # tau <= 0.05 < h/gamma: the discrete Lyapunov lemma applies at every step
    o = run(3e6, every=20., certify=True, tau_max=0.05); t, L, u, c, W, w = o.T; s = t > 1.1e5
    grow = np.where(np.diff(L) > 0)[0]
    print('last growth at t=%.0f, L=%.3f, permanent arrest certified at t=%.0f' % (t[grow[-1] + 1], L[-1], t[-1]))
    same = np.diff(L) == 0; print('largest increment of W at rest: %.1e' % np.nanmax(np.diff(W)[same]))
    fig, ax = plt.subplots(2, 1, figsize=(5.6, 4.2), sharex=True)
    ax[0].semilogy(t[s] / 1e5, W[s], color=BLUE, label='$W_L(C,R)$')
    ax[0].semilogy(t[s] / 1e5, w[s], color=INK, lw=1, ls='--', label='$w(L)$'); ax[0].legend()
    ax[1].plot(t[s] / 1e5, L[s], color=BLUE); ax[1].set(xlabel='$t\\ (\\times10^5)$', ylabel='$L(t)$')
    fig.tight_layout(); fig.savefig('fig_lyapunov.pdf'); fig.savefig('fig_lyapunov.png', dpi=130)


if __name__ == '__main__':
    fig_regimes(); fig_convergence(); fig_law(); fig_lyapunov()
