"""Construction reproductible d'un petit réseau de transport synthétique."""
import numpy as np
import networkx as nx


def construire_reseau():
    """Retourne un graphe non orienté pondéré (poids = temps de trajet fictif)."""
    lignes = {
        "Rouge": ["R1", "R2", "R3", "R4", "R5", "R6", "R7"],
        "Bleue": ["B1", "B2", "B3", "B4", "B5", "B6"],
        "Verte": ["V1", "V2", "V3", "V4", "V5", "V6"],
    }
    G = nx.Graph()
    for nom_ligne, stations in lignes.items():
        for station in stations:
            G.add_node(station, ligne=nom_ligne)
        for a, b in zip(stations[:-1], stations[1:]):
            G.add_edge(a, b, weight=2.0)

    # Correspondances : quelques stations relient plusieurs lignes.
    correspondances = [
        ("R2", "B2", 3.0), ("R4", "B4", 2.0), ("R6", "V3", 3.0),
        ("B3", "V2", 2.0), ("B5", "V5", 3.0), ("R3", "V4", 4.0),
    ]
    for a, b, poids in correspondances:
        G.add_edge(a, b, weight=poids)
    return G


def matrice_adjacence(G, stations=None):
    """A[i,j] > 0 signifie qu'une liaison existe de i vers j."""
    stations = list(stations or sorted(G.nodes))
    A = nx.to_numpy_array(G, nodelist=stations, weight="weight", dtype=float)
    # Le poids est un temps : pour une marche, une liaison rapide doit être favorisée.
    A = np.divide(1.0, A, out=np.zeros_like(A), where=A > 0)
    return stations, A


def matrice_demande(G, stations):
    """Demande OD synthétique : décroît avec la plus courte distance."""
    distances = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    D = np.zeros((len(stations), len(stations)))
    for i, origine in enumerate(stations):
        for j, destination in enumerate(stations):
            if i != j and destination in distances[origine]:
                D[i, j] = np.exp(-distances[origine][destination] / 8.0)
    # Pondération légère : certaines zones émettent/reçoivent plus de demandes.
    attractivite = np.array([1.0 + (i % 4) * 0.18 for i in range(len(stations))])
    D *= attractivite[None, :]
    return D
