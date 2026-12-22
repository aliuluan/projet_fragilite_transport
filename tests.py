"""Tests unitaires élémentaires, sans framework externe."""
import numpy as np
from algorithmes import pagerank, matrice_transition, entropie, svd_energie

# Cycle régulier : toutes les stations ont le même score.
A = np.roll(np.eye(4), 1, axis=1)
x, historique = pagerank(A)
assert np.allclose(x, np.full(4, 0.25))
assert historique[-1] < 1e-12

# La matrice de transition est stochastique en colonnes.
P = matrice_transition(A)
assert np.allclose(P.sum(axis=0), 1.0)

# Entropie uniforme maximale, entropie concentrée nulle.
assert np.isclose(entropie([0.25] * 4), 2.0)
assert np.isclose(entropie([1.0, 0.0, 0.0]), 0.0)

# La SVD conserve 100 % de l'énergie au dernier rang.
M = np.array([[1., 2.], [2., 4.]])
s, energie = svd_energie(M)
assert np.isclose(energie[-1], 1.0)
assert np.isclose(energie[0], 1.0)  # matrice de rang 1

print("Tous les tests passent.")
