import numpy as np
import math

"""
Casos de referencia multiwell (Ozkan) usados para validación
y comparaciones en la app:

- SPE-215031 base (3 pozos, todos en rate)
- Caso Trifila de interferencia operacional (3 pozos, rate/pressure mixto)

Se implementa un núcleo simple en unidades "field" consistente con
los scripts de test, separado del engine SI-pro (ozcan_core/ozcan_multiwell).
"""


# ======================== Núcleo Ozkan (field) ======================== #


def lambda_block(mu, ct, k, s):
    """λ(s) = sqrt(mu * ct * s / k)."""
    return np.sqrt(mu * ct * s / k)


def R_self_field(mu, ct, k_I, k_O, h, L_I, L_O, s):
    """Kernel self (SRV + ORV) en unidades field."""
    lam_I = lambda_block(mu, ct, k_I, s)
    lam_O = lambda_block(mu, ct, k_O, s)
    coth_I = np.cosh(lam_I * L_I) / np.sinh(lam_I * L_I)
    coth_O = np.cosh(lam_O * L_O) / np.sinh(lam_O * L_O)
    term_I = (mu / (k_I * h)) * (1.0 / lam_I) * coth_I
    term_O = (mu / (k_O * h)) * (1.0 / lam_O) * coth_O
    return term_I + term_O


def R_cross_field(mu, ct, k_O, h, D, s):
    """Kernel cross entre dos pozos separados una distancia D."""
    lam_O = lambda_block(mu, ct, k_O, s)
    return (mu / (k_O * h)) * (1.0 / lam_O) * np.exp(-lam_O * np.abs(D))


def R_matrix_field(mu, ct, k_I, k_O, h, L_I, L_O, D_list, s):
    """Matriz R(s) multiwell en dominio de Laplace, unidades field."""
    n = len(D_list)
    R = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                R[i, j] = R_self_field(
                    mu, ct,
                    k_I[i], k_O[i],
                    h[i], L_I[i], L_O[i],
                    s,
                )
            else:
                Dij = float(D_list[j] - D_list[i])
                R[i, j] = R_cross_field(mu, ct, k_O[i], h[i], Dij, s)
    return R


# ====================== Inversión de Laplace (Stehfest) ===================== #


def stehfest_coeff(N: int) -> np.ndarray:
    V = np.zeros(N)
    for k in range(1, N + 1):
        s = 0.0
        for j in range((k + 1) // 2, min(k, N // 2) + 1):
            num = j ** (N // 2) * math.factorial(2 * j)
            den = (
                math.factorial(N // 2 - j)
                * math.factorial(j)
                * math.factorial(j - 1)
                * math.factorial(k - j)
                * math.factorial(2 * j - k)
            )
            s += num / den
        V[k - 1] = s * ((-1) ** (k + N // 2))
    return V


def invert_stehfest_vec(func, t: float, N: int = 14) -> np.ndarray:
    """
    Inversión de Laplace tipo Stehfest para funciones vectoriales.
    `func(s)` debe devolver un vector p_hat(s).
    """
    V = stehfest_coeff(N)
    ln2 = np.log(2.0)
    sample = func(1.0)
    res = np.zeros_like(sample)
    for k in range(1, N + 1):
        s = k * ln2 / t
        res += V[k - 1] * func(s)
    return (ln2 / t) * res


# ========================== Caso SPE-215031 base ========================== #


SPE215031_PARAMS = {
    "mu": 0.02,           # cp (unidades consistentes con ct, k, etc.)
    "ct": 8e-5,           # 1/psi
    "p_ini": 5000.0,      # psi
    # Tres pozos
    "k_I": np.array([0.001, 0.001, 0.001]),      # md
    "k_O": np.array([0.0002, 0.0002, 0.0002]),   # md
    "h":   np.array([100, 100, 100]),            # ft
    "L_I": np.array([200, 200, 200]),            # SRV half-length [ft]
    "L_O": np.array([600, 600, 600]),            # ORV half-length [ft]
    "D_list": np.array([-400.0, 0.0, +400.0]),   # posiciones de pozos [ft]
}


def p_hat_vec_spe(s: float, q_vec: np.ndarray, params: dict) -> np.ndarray:
    R = R_matrix_field(
        params["mu"], params["ct"],
        params["k_I"], params["k_O"],
        params["h"], params["L_I"], params["L_O"],
        params["D_list"], s,
    )
    return R @ q_vec + params["p_ini"] / s


def run_spe215031_case(
    base_params: dict | None = None,
    q_vec: np.ndarray | None = None,
    t_array: np.ndarray | None = None,
    N_stehfest: int = 14,
):
    """
    Ejecuta el caso SPE-215031 multiwell con q constantes por pozo.

    Devuelve:
        t (np.ndarray),
        p_res (np.ndarray [nt x n_wells]),
        p_der (np.ndarray [nt x n_wells])  # dp/d ln t
    """
    if base_params is None:
        base_params = SPE215031_PARAMS
    else:
        tmp = SPE215031_PARAMS.copy()
        tmp.update(base_params)
        base_params = tmp

    if q_vec is None:
        q_vec = np.array([1.0, 1.0, 1.0], dtype=float)
    else:
        q_vec = np.asarray(q_vec, dtype=float)

    if t_array is None:
        t_array = np.logspace(-2, 4, 160)  # s (o tD equivalente)
    else:
        t_array = np.asarray(t_array, dtype=float)

    n_wells = len(q_vec)
    p_res = np.zeros((len(t_array), n_wells))

    for it, tt in enumerate(t_array):
        p_res[it] = invert_stehfest_vec(
            lambda s: p_hat_vec_spe(s, q_vec, base_params),
            tt,
            N=N_stehfest,
        )

    # Derivada logarítmica
    def log_derivative(y, x):
        return np.gradient(y, np.log(x))

    p_der = np.array(
        [log_derivative(p_res[:, i], t_array) for i in range(n_wells)]
    ).T

    return t_array, p_res, p_der


# =================== Caso Trifila – Interferencia operacional =================== #


TRIFILA_PARAMS = {
    # Fluido y roca
    "mu": 0.025,         # cp
    "ct": 7.5e-5,        # 1/psi
    "p_ini": 5600.0,     # psi

    # Geometría de pozos
    "D_list": np.array([-450.0, 0.0, +450.0]),  # ft

    # SRV y ORV
    "L_I": np.array([250.0, 250.0, 250.0]),     # ft
    "L_O": np.array([700.0, 700.0, 700.0]),     # ft

    # Permeabilidades efectivas
    "k_I": np.array([1.5, 1.5, 1.5]),           # md
    "k_O": np.array([0.15, 0.15, 0.15]),        # md

    # Espesor drenado
    "h": np.array([110.0, 110.0, 110.0]),       # ft
}


def solve_mixed_controls_trifila(s: float, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Mezcla RATE/PRESSURE exactamente como en el caso Trifila.
    """
    mu, ct = params["mu"], params["ct"]
    k_I, k_O = params["k_I"], params["k_O"]
    h, L_I, L_O = params["h"], params["L_I"], params["L_O"]
    D_list = params["D_list"]
    p_ini = params["p_ini"]

    R = R_matrix_field(mu, ct, k_I, k_O, h, L_I, L_O, D_list, s)

    n = len(D_list)
    rhs = np.ones(n) * (p_ini / s)

    for i in range(n):
        if params["control_type"][i] == "pressure":
            rhs[i] = params["pwf_target"][i] / s

    R_local = R.copy()
    rhs_local = rhs.copy()

    for i in range(n):
        if params["control_type"][i] == "pressure":
            R_local[i, :] = 0.0
            R_local[i, i] = 1.0

    q_hat = np.linalg.solve(R_local, rhs_local)
    p_hat = R @ q_hat + p_ini / s
    return p_hat, q_hat


def solve_mixed_controls_multi(
    R_field: np.ndarray,
    p_ini_psi: float,
    control_type: list[str],
    q_hat_rate: np.ndarray,
    pwf_target: list[float | None],
    s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Control mixto RATE/PRESSURE genérico para n pozos.

    - R_field: matriz R(s) [psi·day/STB]
    - p_ini_psi: presión inicial de yacimiento [psi]
    - control_type: lista con "rate" o "pressure" por pozo
    - q_hat_rate: vector q̂_i(s) para pozos RATE (los PRESSURE se recalculan)
    - pwf_target: lista de pwf[i] [psi] (o None) por pozo
    - s: valor de Laplace [1/s]
    """
    R = np.asarray(R_field, float)
    n = len(control_type)
    q_hat = np.zeros(n, float)

    is_rate = np.array([ct == "rate" for ct in control_type], bool)
    is_press = np.array([ct == "pressure" for ct in control_type], bool)

    # 1) Asignar q̂ conocidos para pozos en rate
    q_hat[is_rate] = np.asarray(q_hat_rate, float)[is_rate]

    idxR = np.where(is_rate)[0]
    idxP = np.where(is_press)[0]

    if len(idxP) == 0:
        # Solo rate-control: caso directo
        p_hat = R @ q_hat + p_ini_psi / s
        return p_hat, q_hat

    # 2) Sistema para pozos en presión: R_PR q_R + R_PP q_P + p_ini/s = pwf/s
    R_PP = R[np.ix_(idxP, idxP)]
    R_PR = R[np.ix_(idxP, idxR)]
    pwf_arr = np.array([pwf_target[i] for i in idxP], float)

    rhs_P = (pwf_arr - p_ini_psi) / s - (R_PR @ q_hat[idxR])

    q_hat[idxP] = np.linalg.solve(R_PP, rhs_P)

    # 3) Presiones para todos los pozos
    p_hat = R @ q_hat + p_ini_psi / s
    return p_hat, q_hat


def run_trifila_case(
    base_params: dict | None,
    rates: np.ndarray,
    control_type: list[str],
    pwf_target: list[float | None],
    t_days: np.ndarray,
    N_stehfest: int = 14,
):
    """
    Caso general Trifila (n pozos, rate/pressure mixto).

    Devuelve:
        t_days (np.ndarray),
        p_t    (np.ndarray [nt x n_wells])  # presiones absolutas
    """
    if base_params is None:
        base_params = TRIFILA_PARAMS
    else:
        tmp = TRIFILA_PARAMS.copy()
        tmp.update(base_params)
        base_params = tmp

    params_local = base_params.copy()
    params_local["control_type"] = list(control_type)
    params_local["pwf_target"] = list(pwf_target)
    params_local["rates"] = np.asarray(rates, dtype=float)

    n = len(params_local["D_list"])
    t_days = np.asarray(t_days, dtype=float)
    t_sec = t_days * 86400.0

    def p_hat_s(s):
        # Placeholder: mantiene el mismo comportamiento que el script original.
        rr = np.array([
            params_local["rates"][i] if params_local["control_type"][i] == "rate" else None
            for i in range(n)
        ])
        params_local["rate_values"] = rr
        p_vec, _ = solve_mixed_controls_trifila(s, params_local)
        return p_vec

    p_t = []
    for tt in t_sec:
        p_val = invert_stehfest_vec(lambda s: p_hat_s(s), tt, N=N_stehfest)
        p_t.append(p_val)
    return t_days, np.array(p_t)


def run_trifila_three_scenarios(base_params: dict | None = None):
    """
    Ejecuta los 3 escenarios clásicos de Trifila (A, B, C) y devuelve
    drawdown en el pozo central para cada uno.
    """
    t_days = np.logspace(1, 4, 120)

    rates_A = np.array([8000.0, 8000.0, 8000.0])
    ctrl_A = ["rate", "rate", "rate"]
    pwf_A = [None, None, None]

    rates_B = np.array([8000.0, 0.0, 8000.0])
    ctrl_B = ["rate", "rate", "rate"]
    pwf_B = [None, None, None]

    ctrl_C = ["rate", "pressure", "rate"]
    rates_C = np.array([8000.0, np.nan, 8000.0])
    pwf_C = [None, 5600.0, None]

    t_days, pA = run_trifila_case(base_params, rates_A, ctrl_A, pwf_A, t_days)
    _,      pB = run_trifila_case(base_params, rates_B, ctrl_B, pwf_B, t_days)
    _,      pC = run_trifila_case(base_params, rates_C, ctrl_C, pwf_C, t_days)

    dpA = TRIFILA_PARAMS["p_ini"] - pA
    dpB = TRIFILA_PARAMS["p_ini"] - pB
    dpC_pozo2 = TRIFILA_PARAMS["p_ini"] - pC[:, 1]  # pozo central

    return t_days, dpA[:, 1], dpB[:, 1], dpC_pozo2
