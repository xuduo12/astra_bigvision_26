"""tasks_auto_aim_planner_tinympc_tiny_api.cpp + admm.cpp 逐行移植（仅 bound 约束分支）。

workspace 跨调用保持（x/v/vnew/z/znew/g/y/q/r/p/d/Xref/Uref 都是成员）。
"""
from __future__ import annotations

import numpy as np


class TinySolver:
    def __init__(self, A, B, f, Q_diag, R_diag, rho, N, max_acc):
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)
        f = np.asarray(f, dtype=float).reshape(-1, 1)
        Q = np.diag(np.asarray(Q_diag, dtype=float))
        R = np.diag(np.asarray(R_diag, dtype=float))
        nx = A.shape[0]
        nu = B.shape[1]
        self.nx, self.nu, self.N = nx, nu, int(N)
        self.rho = float(rho)
        Q1 = Q + rho * np.eye(nx)
        R1 = R + rho * np.eye(nu)

        Ktp1 = np.zeros((nu, nx))
        Ptp1 = np.diag(np.full(nx, rho))
        Kinf = np.zeros((nu, nx))
        Pinf = np.zeros((nx, nx))
        iters = 0
        for i in range(1000):
            iters = i + 1
            Kinf = np.linalg.inv(R1 + B.T @ Ptp1 @ B) @ B.T @ Ptp1 @ A
            Pinf = Q1 + A.T @ Ptp1 @ (A - B @ Kinf)
            if np.max(np.abs(Kinf - Ktp1)) < 1e-5:
                break
            Ktp1 = Kinf
            Ptp1 = Pinf
        self.riccati_iters = iters
        self.Kinf = Kinf
        self.Pinf = Pinf
        self.Quu_inv = np.linalg.inv(R1 + B.T @ Pinf @ B)
        self.AmBKt = (A - B @ Kinf).T
        self.APf = (self.AmBKt @ Pinf @ f).ravel()
        self.BPf = (B.T @ Pinf @ f).ravel()
        self.A, self.B, self.f = A, B, f
        self.Q = np.diag(Q1).reshape(-1, 1)     # work->Q = (Q + rho I).diagonal()
        self.R = np.diag(R1).reshape(-1, 1)
        # workspace（跨调用保持）
        self.x = np.zeros((nx, self.N))
        self.u = np.zeros((nu, self.N - 1))
        self.q = np.zeros((nx, self.N))
        self.r = np.zeros((nu, self.N - 1))
        self.p = np.zeros((nx, self.N))
        self.d = np.zeros((nu, self.N - 1))
        self.v = np.zeros((nx, self.N))
        self.vnew = np.zeros((nx, self.N))
        self.z = np.zeros((nu, self.N - 1))
        self.znew = np.zeros((nu, self.N - 1))
        self.g = np.zeros((nx, self.N))
        self.y = np.zeros((nu, self.N - 1))
        self.Xref = np.zeros((nx, self.N))
        self.Uref = np.zeros((nu, self.N - 1))
        self.x_min = np.full((nx, self.N), -1e17)
        self.x_max = np.full((nx, self.N), 1e17)
        self.u_min = np.full((nu, self.N - 1), -float(max_acc))
        self.u_max = np.full((nu, self.N - 1), float(max_acc))
        self.abs_pri_tol = 1e-3
        self.abs_dua_tol = 1e-3
        self.max_iter = 10
        self.check_termination = 1
        self.en_state_bound = True
        self.en_input_bound = True
        self.last_solved = 0
        self.last_iters = 0

    def set_x0(self, x0):
        self.x[:, 0] = np.asarray(x0, dtype=float).ravel()

    def _backward_pass_grad(self):
        N = self.N
        for i in range(N - 2, -1, -1):
            self.d[:, i] = (self.Quu_inv @ (self.B.T @ self.p[:, i + 1] + self.r[:, i]
                                            + self.BPf)).ravel()
            self.p[:, i] = (self.q[:, i] + self.AmBKt @ self.p[:, i + 1]
                            - self.Kinf.T @ self.r[:, i] + self.APf).ravel()

    def _forward_pass(self):
        N = self.N
        for i in range(N - 1):
            self.u[:, i] = (-self.Kinf @ self.x[:, i] - self.d[:, i]).ravel()
            self.x[:, i + 1] = (self.A @ self.x[:, i] + self.B @ self.u[:, i]
                                + self.f[:, 0]).ravel()

    def _update_slack(self):
        self.vnew = self.x + self.g
        self.znew = self.u + self.y
        if self.en_state_bound:
            self.vnew = np.minimum(self.x_max, np.maximum(self.x_min, self.vnew))
        if self.en_input_bound:
            self.znew = np.minimum(self.u_max, np.maximum(self.u_min, self.znew))

    def _update_dual(self):
        self.g = self.g + self.x - self.vnew
        self.y = self.y + self.u - self.znew

    def _update_linear_cost(self):
        self.q = -(self.Xref * self.Q) - self.rho * (self.vnew - self.g)
        self.r = -(self.Uref * self.R) - self.rho * (self.znew - self.y)
        self.p[:, self.N - 1] = (-(self.Xref[:, self.N - 1].reshape(1, -1) @ self.Pinf)).ravel() \
            - self.rho * (self.vnew[:, self.N - 1] - self.g[:, self.N - 1])

    def _termination(self):
        pr_s = np.max(np.abs(self.x - self.vnew))
        du_s = np.max(np.abs(self.v - self.vnew)) * self.rho
        pr_i = np.max(np.abs(self.u - self.znew))
        du_i = np.max(np.abs(self.z - self.znew)) * self.rho
        return (pr_s < self.abs_pri_tol and pr_i < self.abs_pri_tol
                and du_s < self.abs_dua_tol and du_i < self.abs_dua_tol)

    def solve(self):
        self.last_solved = 0
        it = 0
        for _ in range(self.max_iter):
            self._backward_pass_grad()
            self._forward_pass()
            self._update_slack()
            self._update_dual()
            self._update_linear_cost()
            it += 1
            if it % self.check_termination == 0 and self._termination():
                self.last_solved = 1
                break
            self.v = self.vnew.copy()
            self.z = self.znew.copy()
        self.last_iters = it
        return self.last_solved
