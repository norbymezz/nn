import numpy as np
import matplotlib.pyplot as plt

from engine.reference_cases import (
    TRIFILA_PARAMS,
    run_trifila_three_scenarios,
)


if __name__ == "__main__":
    # Ejecuta los tres escenarios Trifila (A,B,C) con el motor compartido
    t_days, dpA_c, dpB_c, dpC_c = run_trifila_three_scenarios(TRIFILA_PARAMS)

    plt.figure(figsize=(10, 6))
    plt.loglog(t_days, dpA_c, label="Tres pozos activos (Pozo Central)", color="blue")
    plt.loglog(t_days, dpB_c, label="Pozos laterales activos, Pozo central cerrado", color="orange")
    plt.loglog(t_days, dpC_c, label="PresiA3n inducida en Pozo Central (cerrado)", color="green")

    plt.xlabel("Tiempo, dA-as")
    plt.ylabel("I\"p_wf (psi)")
    plt.title("Caso Trifila – Interferencia Operacional entre Pozos Paralelos")
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend()
    plt.show()

