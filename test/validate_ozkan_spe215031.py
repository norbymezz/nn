import numpy as np
import matplotlib.pyplot as plt

from engine.reference_cases import (
    SPE215031_PARAMS,
    run_spe215031_case,
)


if __name__ == "__main__":
    # Ejecuta el caso SPE-215031 base usando el motor compartido
    t, p_res, p_der = run_spe215031_case(SPE215031_PARAMS)

    n_wells = p_res.shape[1]

    # 1) Presión vs tiempo
    plt.figure(figsize=(10, 6))
    for i in range(n_wells):
        plt.loglog(t, p_res[:, i], label=f"Pozo {i+1}")
    plt.xlabel("t (s o tD)")
    plt.ylabel("PresiA3n p(t)")
    plt.title("PresiA3n vs tiempo – Modelo Ozkan (multiwell)")
    plt.legend()
    plt.grid(True, which="both")
    plt.show()

    # 2) Derivada logarítmica
    plt.figure(figsize=(10, 6))
    for i in range(n_wells):
        plt.semilogx(t, p_der[:, i], label=f"Pozo {i+1}")
    plt.xlabel("t")
    plt.ylabel("dp/d ln t")
    plt.title("Derivada logarA-tmica – Ozkan multiwell")
    plt.legend()
    plt.grid(True, which="both")
    plt.show()

    # 3) Comparar pozo central vs laterales
    plt.figure(figsize=(10, 6))
    for i in range(n_wells):
        plt.loglog(t, p_res[:, i], "--", linewidth=1, alpha=0.3)
    plt.loglog(t, p_res[:, 1], "k-", linewidth=2, label="Pozo central")
    plt.loglog(t, p_res[:, 0], "r--", label="Pozo lateral 1")
    plt.loglog(t, p_res[:, 2], "b--", label="Pozo lateral 2")
    plt.xlabel("t")
    plt.ylabel("p(t)")
    plt.title("Interferencia – pozo central vs laterales")
    plt.legend()
    plt.grid(True, which="both")
    plt.show()

