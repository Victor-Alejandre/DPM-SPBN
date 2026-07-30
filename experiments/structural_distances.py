import numpy as np 
import pybnesian as pb


def arcs_to_adjacency_matrix(arcs, node_map):
    """
    Convert a list of arcs to an adjacency matrix.

    Parameters:
    arcs (list of tuples): List of arcs (edges) in the graph, represented as tuples of letters.
    node_map (dict): Mapping from letters to integer node identifiers.

    Returns:
    numpy.ndarray: Adjacency matrix of the graph.
    """
    num_nodes = len(node_map)
    adj_matrix = np.zeros((num_nodes, num_nodes), dtype=int)

    for arc in arcs:
        # Map letters to integer node identifiers
        i, j = node_map[arc[0]], node_map[arc[1]]
        adj_matrix[i, j] = 1
        adj_matrix[j, i] = 1  # For undirected graphs

    return adj_matrix

def hamming_distance(arcs1, arcs2, node_map):
    """
    Compute the Hamming distance between two graphs represented as lists of arcs.

    Parameters:
    arcs1 (list of tuples): List of arcs (edges) in the first graph.
    arcs2 (list of tuples): List of arcs (edges) in the second graph.
    num_nodes (int): Number of nodes in the graphs.

    Returns:
    int: The Hamming distance between the two graphs.
    """
    # Convert arcs to adjacency matrices
    graph1 = arcs_to_adjacency_matrix(arcs1, node_map)
    graph2 = arcs_to_adjacency_matrix(arcs2, node_map)

    # Compute the Hamming distance between the adjacency matrices
    hamming_dist = np.sum(np.abs(graph1 - graph2))/2

    return hamming_dist


def structural_hamming_distance(pdag1, pdag2):
    """
    Calculate the Structural Hamming Distance (SHD) between two PDAGs.

    Parameters:
    pdag1, pdag2: PDAG
        The two PDAGs to be compared.

    Returns:
    int
        The Structural Hamming Distance between the two PDAGs.
    """
    # Ensure both PDAGs have the same nodes
    assert set(pdag1.nodes()) == set(pdag2.nodes()), "PDAGs must have the same nodes"

    shd = 0

    edges1 = set(pdag1.edges())
    edges2 = set(pdag2.edges())
    arcs1 = set(pdag1.arcs())
    arcs2 = set(pdag2.arcs())

    for edge in edges1:
        if edge not in edges2:
            shd += 1
        
    for edge in edges2:
        if edge not in edges1:
            shd += 1

    for arc in arcs1:
        if arc not in arcs2:
            if (arc[1], arc[0]) not in edges2 and (arc[0], arc[1]) not in edges2:
                shd += 1

    for arc in arcs2:
        if arc not in arcs1:
            if (arc[1], arc[0]) not in edges1 and (arc[0], arc[1]) not in edges1:
                shd += 1

    return shd

def node_type_hamming_distance(node_types1, node_types2):
    distance = 0
    for i in range(0, len(node_types1)):
        if node_types1[i] != node_types2[i]:
            distance += 1

    return distance