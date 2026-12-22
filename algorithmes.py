"""Algorithmes numériques reconstruits avec NumPy."""
import numpy as np


def matrice_transition(A):
    """Matrice de transition en colonnes : P[j,i] = proba(i -> j)."""
    degres = A.sum(axis=1)
    P = np.divide(A.T, degres, out=np.zeros_like(A.T), where=degres > 0)
    puits = np.flatnonzero(degres == 0)
    if len(puits):
        P[:, puits] = 1.0 / len(A)
    return P


def pagerank(A, alpha=0.85, tol=1e-12, max_iter=20_000):
    """PageRank par itération de puissance ; renvoie score et historique."""
    n = len(A)
    v = np.full(n, 1.0 / n)
    P = matrice_transition(A)
    x = v.copy()
    ecarts = []
    for _ in range(max_iter):
        suivant = alpha * (P @ x) + (1 - alpha) * v
        ecarts.append(np.linalg.norm(suivant - x, ord=1))
        x = suivant
        if ecarts[-1] < tol:
            return x, ecarts
    raise RuntimeError("PageRank n'a pas convergé")


def marche_monte_carlo(A, nb_pas=100_000, alpha=0.85, graine=0):
    """Fréquences de visite d'un marcheur avec téléportation."""
    rng = np.random.default_rng(graine)
    n = len(A)
    voisins = [np.flatnonzero(A[i]) for i in range(n)]
    position = 0
    visites = np.zeros(n)
    for _ in range(nb_pas):
        if rng.random() >= alpha or len(voisins[position]) == 0:
            position = int(rng.integers(n))
        else:
            poids = A[position, voisins[position]]
            proba = poids / poids.sum()
            position = int(rng.choice(voisins[position], p=proba))
        visites[position] += 1
    return visites / nb_pas


def entropie(probabilites):
    """Entropie de Shannon en bits ; les termes de probabilité nulle valent 0."""
    p = np.asarray(probabilites, dtype=float)
    p = p[p > 0]
    if len(p) == 0:
        return 0.0
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def svd_energie(M):
    """Valeurs singulières et fraction cumulée de l'énergie de Frobenius."""
    _, s, _ = np.linalg.svd(M, full_matrices=False)
    energie = np.cumsum(s ** 2) / np.sum(s ** 2)
    return s, energie
