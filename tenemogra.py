# tenemogra: Temporal Network Modeling with Graph Rewriting
#
# Version 1.0
# December 27, 2026
#
# Copyright by Hiroki Sayama 2026
# sayama@binghamton.edu
#
# https://github.com/hsayama/tenemogra

import random
from math import comb
import numpy as np
import sympy as sym
import networkx as nx
from itertools import combinations, permutations, product, groupby


def graph_string(g, node_state_key = None, edge_state_key = None):
    '''
    This function produces a standardized string representation of the structure and states of a given (sub)graph g.
    The keys for node states and/or edge states can also be specified. The default key is set to None, which skips state encoding.    
    '''

    s = ''
    for j in sorted(list(g.nodes)):
        if node_state_key != None:
            s += '(' + str(j) + ',' + str(g.nodes[j][node_state_key]) + ')'
        else:
            s += '(' + str(j) + ')'            
    s += ':'
    if g.is_directed():
        eds = sorted(list(g.edges))
    else:
        eds = sorted(map(sorted, list(g.edges)))
    for n1, n2 in eds: 
        if edge_state_key != None:
            s += '[' + str(n1) + ',' + str(n2) + ',' + str(g.edges[n1, n2][edge_state_key]) + ']'
        else:
            s += '[' + str(n1) + ',' + str(n2) + ']'
    return s


def standardize(g, node_state_key = None, edge_state_key = None, return_node_mapping = False):
    '''
    This function renumbers the nodes in a given graph object in a standardized order and returns a new graph.
    Nodes are grouped by (1) degree in descending order, (2) in-degree in descending order (if directed), (3) node state (if any), and 
    (4) (outgoing) edges' states (if any), and the smallest graph string across orderings within each group is chosen.
    The keys for node states and/or edge states can also be specified. The default key is set to None, which skips state encoding.
    If return_node_mapping is True, both the new graph and the node mapping are returned.
    '''

    directed = g.is_directed()

    def key(j):
        return (-g.degree(j),
                -g.in_degree(j) if directed else 0,
                0 if node_state_key is None else g.nodes[j][node_state_key],
                0 if edge_state_key is None else sorted(g.edges[j, j2][edge_state_key] for j2 in g.adj[j]))

    node_groups = [list(grp) for _, grp in groupby(sorted(g.nodes, key = key), key = key)]

    best = None
    for plan in product(*(permutations(grp) for grp in node_groups)):
        g_node_mapping = {old: new for new, old in enumerate(n for grp in plan for n in grp)}
        g_new = nx.relabel_nodes(g, mapping = g_node_mapping, copy = True)
        s_new = graph_string(g_new, node_state_key, edge_state_key)
        if best is None or s_new < best[0]:
            best = (s_new, g_new, g_node_mapping)

    return (best[1], best[2]) if return_node_mapping else best[1]


def allsubsets(S, m):
    '''
    This function returns a set of all subsets of S whose size is m.
    '''

    result = set([])
    for i in range(m, min(len(S), m) + 1): # implemented with a for loop for future extensions to include smaller-than-m subsets
        result = result.union(combinations(S, i))
    return result

    
def collect_sample(G, sample_n, m = 3, node_state_key = None, edge_state_key = None, progress = False, seed = None):
    '''
    This function collects samples of rewriting events from G, a list (time series) of network snapshots.
    sample_n is the number of sample points, and m is the size of the subgraphs sampled.
    If progress is set to True, the progress status is printed out as the sampling takes place.
    random.Random() is used for fast sampling, and seed can be specified if needed.

    This function returns (sample, subgraph_components) with the following definition:
     - sample: a dictionary of dictionaries that stores the frequencies of sampled subgraph transitions S -> R
               (subgraph strings are used as keys in the dictionaries; note that S is standardized but R is not)
     - subgraph_components: a dictionary that maps the graph string of a subgraph to a list of graph strings of all of its subgraphs 
    '''

    counts = np.array([comb(G[t].number_of_nodes(), m) for t in range(len(G) - 1)], dtype = float)
    if counts.sum() == 0:
        raise ValueError(f'Need at least two graph snapshots, with at least {m} nodes except for the last time point.')
    cdf = np.cumsum(counts / counts.sum())
    cdf /= cdf[-1]

    rng = random.Random(int(np.random.randint(2**31)) if seed is None else seed)

    node_lists = {t: list(G[t].nodes) for t in range(len(G))}
    sample = {}
    subgraph_components = {}

    report_interval = max(1, round(sample_n / 100))

    for i in range(sample_n):
        if progress:
            if i % report_interval == 0:
                print(str(round(i / sample_n * 100)) + '%', end = ' ')

        # choosing time
        u = rng.random()
        t = int(cdf.searchsorted(u, side = 'right'))
        g, g_next = G[t], G[t+1]
        directed = g_next.is_directed()

        # choosing m-node subgraph
        selected = rng.sample(node_lists[t], m)

        s = g.subgraph(selected)
        s, nodes_mapping = standardize(s, return_node_mapping = True, node_state_key = node_state_key, edge_state_key = edge_state_key)

        # extracting its corresponding subgraph in the next time step
        replacing = [j for j in selected if j in g_next]
        new_neighbors = []
        for j in replacing:
            new_neighbors.extend(g_next.adj[j])
            if directed:
                new_neighbors.extend(g_next.predecessors(j))
        replacing.extend([j for j in new_neighbors if j not in g])
        replacing = set(replacing)
        r = g_next.subgraph(replacing)

        # nodes in r are renumbered the same way as in s
        # newly appeared nodes will be given new ids
        # (starting with k where k is the size of s)
        directed = r.is_directed()
        r_nodes = sorted(list(r.nodes), 
                         key = lambda j: (
                                         -r.degree(j), 
                                         -r.in_degree(j) if directed else 0,
                                         0 if node_state_key == None else r.nodes[j][node_state_key],
                                         0 if edge_state_key == None else sorted([r.edges[j, j2][edge_state_key] for j2 in r.adj[j]])
                                         )
                        )
        k = s.number_of_nodes()
        for j in r_nodes:
            if j not in nodes_mapping:
                nodes_mapping[j] = k
                k += 1
        r = nx.relabel_nodes(r, mapping = nodes_mapping, copy = True)

        s_string = graph_string(s, node_state_key = node_state_key, edge_state_key = edge_state_key)
        r_string = graph_string(r, node_state_key = node_state_key, edge_state_key = edge_state_key)
        if s_string in sample:
            if r_string in sample[s_string]:
                sample[s_string][r_string] += 1
            else:
                sample[s_string][r_string] = 1
        else:
            sample[s_string] = {r_string: 1}

        if s_string not in subgraph_components:
            LHS = [standardize(nx.subgraph(s, nds), node_state_key = node_state_key, edge_state_key = edge_state_key) 
                   for nds in allsubsets(s.nodes(), m = m)]
            subgraph_components[s_string] = list(map(lambda x: graph_string(x, node_state_key = node_state_key, edge_state_key = edge_state_key), LHS))
        if r_string not in subgraph_components:
            RHS = [standardize(nx.subgraph(r, nds), node_state_key = node_state_key, edge_state_key = edge_state_key) 
                   for nds in allsubsets(r.nodes(), m = m)]
            subgraph_components[r_string] = list(map(lambda x: graph_string(x, node_state_key = node_state_key, edge_state_key = edge_state_key), RHS))

    if progress:
        print('100%')

    return sample, subgraph_components


class tenemograModel:
    def __init__(self):
          self.coefficient_matrix = None
          self.all_standard_subgraphs = None
          self.sympy_model_equations = None


def model(G, sample_n, m = 3, node_state_key = None, edge_state_key = None, progress = False,
          output_coefficient_matrix = True,
          output_all_standard_subgraphs = True,
          output_sympy_model_equations = False,
          seed = None
         ):
    '''
    This function constructs a linear dynamical system model from the provided temporal network data (G, a list of network snapshots).
    sample_n is the number of sample points, and m is the size of the subgraphs sampled.
    The keys for node states and/or edge states can also be specified. The default key is set to None, which skips state encoding.    
    If progress is set to True, the progress status is printed out as the sampling takes place.

    This function returns a tenemograModel object that can have the following attributes (the first two are included by default):
      - coefficient_matrix: Coefficient matrix of a discrete-time linear dynamical model
      - all_standard_subgraphs: List of all standard subgraphs that are modeled in the linear dynamical system.
      - sympy_model_equations: List of SymPy model equations.
    '''

    if progress:
        print('Sampling subgraph rewriting events...')

    sample, subgraph_components = collect_sample(G, sample_n, m, node_state_key, edge_state_key, progress, seed)

    all_standard_subgraphs = set([])
    for s_string in sample:
        all_standard_subgraphs = all_standard_subgraphs.union(subgraph_components[s_string])
        for r_string in sample[s_string]:
            all_standard_subgraphs = all_standard_subgraphs.union(subgraph_components[r_string])
    
    all_standard_subgraphs = sorted(list(all_standard_subgraphs), key = lambda x: (x.count('('), x.count('['), x))

    standard_set = set(all_standard_subgraphs)
    non_standard_subgraphs = {r for row in sample.values() for r in row if r not in standard_set}
    non_standard_subgraphs = sorted(non_standard_subgraphs, key = lambda x: (x.count('('), x.count('['), x))
    
    # make a list of all subgraphs combined
    all_subgraphs = all_standard_subgraphs + non_standard_subgraphs

    dim_s = len(all_standard_subgraphs)
    dim_a = len(all_subgraphs)
    
    PR = {
        s: {r: sample[s][r] / sum(sample[s].values()) for r in sample[s]}
        for s in sample
    }
    
    for s in all_standard_subgraphs: # prepare PR[s] for all standard subgraph entries as s
        if s not in PR:
            PR[s] = {}
        for r in all_subgraphs: # prepare PR[s][r] for all subgraph entries as r
            if r not in PR[s]:
                PR[s][r] = 0.
    
    # Constructing model dynamical equations for all standard subgraphs

    if progress:
        print(f'Constructing model equations for {dim_s} dimensions...')
    
    x = list(map(sym.Symbol, ['x' + str(i) for i in range(dim_s)]))
    xprime = list(map(sym.Symbol, ['xprime' + str(i) for i in range(dim_s)])) # next values of x_i
    t = sym.Symbol('t')
    
    model_eqs = []
    
    # x_i(t+1) = x_i(t) + Sum(s in all standard subgraph) Sum(r in all subgraph) x_s PR(r|s) [ r.count(i) - s.count(i) ]
    
    for i in range(dim_s):
        
        if progress:
            print(i, end = '... ')

        model_eqs.append(
            sym.Equality(xprime[i], 
                         x[i] + \
                         sum(
                             sum(
                                 # s = all_standard_subgraphs[j]
                                 # r = all_subgraphs[k]
                                 0. if PR[all_standard_subgraphs[j]][all_subgraphs[k]] == 0. else \
                                 x[j] * PR[all_standard_subgraphs[j]][all_subgraphs[k]] * \
                                 (
                                    subgraph_components[all_subgraphs[k]].count(all_standard_subgraphs[i]) - \
                                    subgraph_components[all_standard_subgraphs[j]].count(all_standard_subgraphs[i])
                                 )
                                 for j in range(dim_s)
                             )
                             for k in range(dim_a)
                         ))
        )
    
    if progress:
        print('\nModel equations completed')
    
    A = np.zeros([dim_s, dim_s])
    for i in range(dim_s):
        for j in range(dim_s):
            A[i, j] = model_eqs[i].rhs.coeff('x'+str(j))

    final_result = tenemograModel()
    if output_coefficient_matrix:
        final_result.coefficient_matrix = A
    if output_all_standard_subgraphs:
        final_result.all_standard_subgraphs = all_standard_subgraphs
    if output_sympy_model_equations:
        final_result.sympy_model_equations = model_eqs
    
    return final_result
