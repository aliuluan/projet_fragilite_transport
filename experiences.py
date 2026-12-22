"""Expériences quantitatives sur la fragilité du réseau."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from reseau import construire_reseau, matrice_adjacence, matrice_demande
from algorithmes import pagerank, marche_monte_carlo, entropie, svd_energie

DOSSIER = Path(__file__).parent / "figures"


def indicateurs_accessibilite(G):
    """Fraction de paires connectées et distance moyenne des paires connectées."""
    n = len(G)
    distances = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    valeurs = [d for origine in distances.values() for d in origine.values() if d > 0]
    possibles = n * (n - 1)
    fraction = len(valeurs) / possibles if possibles else 0.0
    moyenne = float(np.mean(valeurs)) if valeurs else float("inf")
    return fraction, moyenne


def experience_importance(G, stations, A):
    print("\n=== 1. Importance structurelle ===")
    scores, _ = pagerank(A)
    degres = A.sum(axis=1)
    connexions = np.array([G.degree(s) for s in stations])
    print("Top PageRank :", [stations[i] for i in np.argsort(-scores)[:5]])
    print("Top degré pondéré :", [stations[i] for i in np.argsort(-degres)[:5]])
    print("Top nombre de liaisons :", [stations[i] for i in np.argsort(-connexions)[:5]])
    h = entropie(scores)
    print(f"Entropie de la distribution PageRank : {h:.3f} bits "
          f"(maximum théorique {np.log2(len(stations)):.3f})")


def experience_fermetures(G, stations):
    print("\n=== 2. Conséquences des fermetures ===")
    base_conn, base_dist = indicateurs_accessibilite(G)
    impacts = []
    for station in stations:
        H = G.copy()
        H.remove_node(station)
        conn, dist = indicateurs_accessibilite(H)
        perte_conn = base_conn - conn
        hausse_dist = (dist / base_dist - 1) if np.isfinite(dist) else float("inf")
        # Score combiné : la perte de connexité pèse davantage que la hausse des distances.
        score = 100 * perte_conn + max(0, hausse_dist) * 10
        impacts.append(score)
    ordre = np.argsort(-np.asarray(impacts))
    for i in ordre[:8]:
        print(f"{stations[i]:>3} : impact={impacts[i]:6.2f}")
    plt.figure()
    plt.bar([stations[i] for i in ordre], np.asarray(impacts)[ordre])
    plt.xticks(rotation=45)
    plt.ylabel("Indice synthétique d'impact")
    plt.title("Impact de la fermeture de chaque station")
    plt.tight_layout()
    plt.savefig(DOSSIER / "impact_fermetures.png", dpi=140)
    plt.close()
    return impacts


def experience_marche(A):
    print("\n=== 3. Marche aléatoire et convergence ===")
    exact, historique = pagerank(A)
    tailles = [1_000, 5_000, 20_000, 100_000, 500_000]
    erreurs = []
    for n in tailles:
        estim = marche_monte_carlo(A, nb_pas=n, graine=42)
        erreur = np.linalg.norm(estim - exact, ord=1)
        erreurs.append(erreur)
        print(f"{n:>7} pas : erreur L1 = {erreur:.5f}")
    plt.figure()
    plt.loglog(tailles, erreurs, "o-", label="erreur Monte-Carlo")
    plt.loglog(tailles, erreurs[0] * np.sqrt(tailles[0] / np.array(tailles)),
               "--", label="référence 1/sqrt(N)")
    plt.xlabel("Nombre de pas")
    plt.ylabel("Erreur L1")
    plt.legend()
    plt.title("Convergence de l'estimation Monte-Carlo")
    plt.tight_layout()
    plt.savefig(DOSSIER / "convergence_monte_carlo.png", dpi=140)
    plt.close()

    print("\nEffet de alpha :")
    for alpha in (0.50, 0.75, 0.85, 0.95, 0.99):
        score, ecarts = pagerank(A, alpha=alpha)
        P = __import__("algorithmes").matrice_transition(A)
        cond = np.linalg.cond(np.eye(len(A)) - alpha * P)
        print(f"alpha={alpha:.2f} : {len(ecarts):4d} itérations, "
              f"conditionnement={cond:.2f}, station dominante="
              f"{np.argmax(score)}")


def experience_svd(G, stations):
    print("\n=== 4. Compression de la demande origine-destination ===")
    D = matrice_demande(G, stations)
    s, energie = svd_energie(D)
    for seuil in (0.50, 0.80, 0.90, 0.95, 0.99):
        rang = int(np.searchsorted(energie, seuil) + 1)
        print(f"{seuil:.0%} de l'énergie : rang {rang} / {len(s)}")
    plt.figure()
    plt.plot(np.arange(1, len(energie) + 1), energie, "o-")
    plt.axhline(0.90, linestyle="--", label="90 %")
    plt.xlabel("Rang conservé")
    plt.ylabel("Énergie cumulée")
    plt.ylim(0, 1.02)
    plt.legend()
    plt.title("Énergie conservée par approximation de rang faible")
    plt.tight_layout()
    plt.savefig(DOSSIER / "energie_svd.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    DOSSIER.mkdir(exist_ok=True)
    G = construire_reseau()
    stations, A = matrice_adjacence(G)
    print(f"Réseau : {len(stations)} stations, {G.number_of_edges()} liaisons")
    experience_importance(G, stations, A)
    experience_fermetures(G, stations)
    experience_marche(A)
    experience_svd(G, stations)
