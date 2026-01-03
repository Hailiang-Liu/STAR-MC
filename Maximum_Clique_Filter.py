"""
Maximum_Clique_Filter.py

@author: Hailiang Liu
"""

import subprocess
import numpy as np
from Graph_Processing import *

# Estimates real average speeds by filtering malicious data using maximum clique filter algorithm
def Maximum_Clique_Filter(speed, eps, time_end_string, gridno):
    """
    Parameters
    ----------
    speed : Velocity data from all mobile terminals

    eps : The distance threshold between velocity vectors of different mobile terminals

    time_end_string : The target prediction time

    gridno : Grid number

    Returns
    -------
    Velocity data excluding terminals in maximum clique
    """

    # Undirected Graph Construction
    n = len(speed)
    graph = np.zeros((n, n), dtype=int)

    for i in range(n - 1):
        for j in range(i + 1, n):
            dis = np.abs(speed[i] - speed[j])
            if dis < eps:
                graph[i, j] = 1
                graph[j, i] = 1

    # Perform community segmentation and identify the largest community T_max
    node_community = [i for i in range(n)]
    T = {u: {u} for u in range(n)}

    iteration = 0
    max_iterations = 100

    while True and iteration < max_iterations:
        phi = False

        for u in range(n):
            H_prev = 0
            current_comm = node_community[u]
            best_comm = current_comm

            T[u].remove(u)

            # Traverse neighbors
            for v in range(n):
                if v == u:
                    continue

                T[u].add(v)

                # Calculate modularity
                H_curr = 0
                m = np.sum(graph, axis=1) / 2

                for i in range(n):
                    for j in range(n):
                        if T[u] == T[v]:
                            M_ij = graph[i][j]
                            d_i = np.sum(graph[i])
                            d_j = np.sum(graph[j])

                            H_curr += (M_ij - (d_i * d_j) / (2 * m))

                if H_curr > H_prev:
                    H_prev = H_curr
                    best_comm = v

                T[u].remove(v)

            if T[best_comm] != T[u]:
                T[best_comm].add(u)
                phi = True
            else:
                T[u].add(u)

        if phi == False:
            break

        iteration += 1

    largest_T = None
    max_size = 0

    for comm_id, members in T.items():
        if len(members) > max_size:
            max_size = len(members)
            largest_T = members

    if largest_T:
        nodes = sorted(list(largest_T))

        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(nodes)}

        subgraph_size = len(nodes)
        subgraph = np.zeros((subgraph_size, subgraph_size))

        for old_i in nodes:
            for old_j in nodes:
                new_i = index_map[old_i]
                new_j = index_map[old_j]
                subgraph[new_i][new_j] = graph[old_i][old_j]

    # Generate .bin
    adj_file_path = f'bin_file/{time_end_string}_{gridno}/b_adj.txt'
    degree_file_path = f'bin_file/{time_end_string}_{gridno}/b_degree.txt'

    Ensure_Directory_Exists(adj_file_path)
    Ensure_Directory_Exists(degree_file_path)

    Find_Connected_Vertices(subgraph, adj_file_path)
    Calculate_Degree(subgraph, degree_file_path)

    # Execute the BRB algorithm
    result = subprocess.run(['./MC-BRB/MC-BRB.exe', 'MC-BRB', f'./bin_file/{time_end_string}_{gridno}'],
                            capture_output=True,
                            text=True)

    output = result.stdout

    lines = output.strip().split('\n')

    # Convert to integers
    max_clique = [int(line) for line in lines]

    # Remove vertices involved in the maximum clique
    if len(speed) != len(max_clique) and len(max_clique) != 1:
        for index in sorted(max_clique, reverse=True):
            del speed[index]

    return speed