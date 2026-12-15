from __future__ import annotations

import graphviz, os
import networkx as nx

from pathlib import Path
from math import sqrt, inf
from datetime import datetime
from utils.rng import get_rng
from .mcts_tree import MCTSTree
from typing import Any, Callable
from interfaces import GraphLike, LabelingFunction, Perturbation, PerturbationHeuristic, PerturbationChain, AppliedPerturbation

class NaturalOrderNodePerturbationHeuristic(PerturbationHeuristic[Any]):
    def __init__(self, graph: GraphLike, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)
        self.traversed_nodes: list[Any] = []

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        candidate_nodes = sorted([n for n in list(graph.nodes) if n not in self.traversed_nodes])

        if len(candidate_nodes) > 0:
            self.traversed_nodes.append(candidate_nodes[0])
            return True
        else:
            return False
 
    def current(self) -> Any:
        return self.traversed_nodes[-1]

    def back(self) -> None:
        try:
            self.traversed_nodes.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        return graph.has_node(self.current())

    def reset(self) -> None:
        self.traversed_nodes.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_nodes) > 1:
            node = self.traversed_nodes[-1]

            self.traversed_nodes.clear()
            self.traversed_nodes.append(node)
    
    def add(self, element: Any) -> None:
        self.traversed_nodes.append(element)

class NaturalOrderEdgePerturbationHeuristic(PerturbationHeuristic[tuple[Any, Any]]):
    def __init__(self, graph: GraphLike, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)
        self.traversed_edges: list[tuple[Any, Any]] = []

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        candidate_edges = sorted([e for e in list(graph.edges) if e not in self.traversed_edges], key = lambda x: x[0])

        if len(candidate_edges) > 0:
            self.traversed_edges.append(candidate_edges[0])
            return True
        else:
            return False
            
    def current(self) -> tuple[Any, Any]:
        return self.traversed_edges[-1]

    def back(self) -> None:
        try:
            self.traversed_edges.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        u, v = self.current()
        return graph.has_edge(u, v)

    def reset(self) -> None:
        self.traversed_edges.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_edges) > 1:
            edge = self.traversed_edges[-1]
            
            self.traversed_edges.clear()
            self.traversed_edges.append(edge)

    def add(self, element: tuple[Any, Any]) -> None:
        self.traversed_edges.append(element)

node_perturbation_types: set[str] = {
    'removed_nodes'
}

def node_shortest_path_distance(a: Any, b: Any, graph: GraphLike) -> float:
    if a not in graph.nodes or b not in graph.nodes:
        return inf

    return nx.shortest_path_length(graph, source = a, target = b) if nx.has_path(graph, a, b) else inf # type: ignore

node_distance_functions: dict[str, Callable[[Any, Any, GraphLike], float]] = {
    'shortest_path_distance': node_shortest_path_distance
}

class ProximityNodePerturbationHeuristic(PerturbationHeuristic[Any]):
    def __init__(self, graph: GraphLike, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)

        self.graph = graph.copy()
        self.traversed_nodes: list[Any] = []

        key = kwargs['distance_func'] if 'distance_func' in kwargs else 'shortest_path_distance'
        self.distance_func = node_distance_functions[key]

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        perturbed_nodes_raw: list[dict[str, Any]] = []
        candidate_nodes = [n for n in list(graph.nodes) if n not in self.traversed_nodes]
        
        for perturbation in reversed(chain):
            for perturbation_type in node_perturbation_types:
                if perturbation_type in perturbation.changes:
                    perturbed_nodes_raw.extend(perturbation.changes[perturbation_type])

        if len(perturbed_nodes_raw) == 0:
            if len(candidate_nodes) > 0:
                self.traversed_nodes.append(candidate_nodes[0])
                return True
            else:
                return False

        perturbed_nodes = [perturbed_node['id'] for perturbed_node in perturbed_nodes_raw]
        
        candidate_nodes.sort(
            key = lambda candidate_node:
                sum([self.distance_func(candidate_node, perturbed_node, self.graph) for perturbed_node in perturbed_nodes])
                / len(perturbed_nodes)
        )
        
        if len(candidate_nodes) > 0:
            self.traversed_nodes.append(candidate_nodes[0])
            return True
        else:
            return False

    def current(self) -> tuple[Any, Any]:
        return self.traversed_nodes[-1]

    def back(self) -> None:
        try:
            self.traversed_nodes.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        return graph.has_node(self.current())

    def reset(self) -> None:
        self.traversed_nodes.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_nodes) > 1:
            node = self.traversed_nodes[-1]
            
            self.traversed_nodes.clear()
            self.traversed_nodes.append(node)

    def add(self, element: Any) -> None:
        self.traversed_nodes.append(element)

edge_perturbation_types: set[str] = {
    'added_edges',
    'removed_edges'
}

def edge_shortest_path_distance(a: tuple[Any, Any], b: tuple[Any, Any], graph: GraphLike) -> float:
    return min([node_shortest_path_distance(u, v, graph) for v in b for u in a])

edge_distance_functions: dict[str, Callable[[tuple[Any, Any], tuple[Any, Any], GraphLike], float]] = {
    'shortest_path_distance': edge_shortest_path_distance
}

class ProximityEdgePerturbationHeuristic(PerturbationHeuristic[tuple[Any, Any]]):
    def __init__(self, graph: GraphLike, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)

        self.graph = graph.copy()
        self.traversed_edges: list[tuple[Any, Any]] = []

        key = kwargs['distance_func'] if 'distance_func' in kwargs else 'shortest_path_distance'
        self.distance_func = edge_distance_functions[key]

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        perturbed_edges_raw: list[dict[str, Any]] = []
        candidate_edges = [e for e in list(graph.edges) if e not in self.traversed_edges]
        
        for perturbation in reversed(chain):
            for perturbation_type in edge_perturbation_types:
                if perturbation_type in perturbation.changes:
                    perturbed_edges_raw.extend(perturbation.changes[perturbation_type])
                    
        if len(perturbed_edges_raw) == 0:
            if len(candidate_edges) > 0:
                self.traversed_edges.append(candidate_edges[0])
                return True
            else:
                return False

        perturbed_edges = [(perturbed_edge['u'], perturbed_edge['v']) for perturbed_edge in perturbed_edges_raw]
        
        candidate_edges.sort(
            key = lambda candidate_edge:
                sum([self.distance_func(candidate_edge, perturbed_edge, self.graph) for perturbed_edge in perturbed_edges])
                / len(perturbed_edges)
        )
        
        if len(candidate_edges) > 0:
            self.traversed_edges.append(candidate_edges[0])
            return True
        else:
            return False

    def current(self) -> tuple[Any, Any]:
        return self.traversed_edges[-1]

    def back(self) -> None:
        try:
            self.traversed_edges.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        u, v = self.current()
        return graph.has_edge(u, v)

    def reset(self) -> None:
        self.traversed_edges.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_edges) > 1:
            edge = self.traversed_edges[-1]
            
            self.traversed_edges.clear()
            self.traversed_edges.append(edge)

    def add(self, element: tuple[Any, Any]) -> None:
        self.traversed_edges.append(element)

class CentralityNodePerturbationHeuristic(PerturbationHeuristic[Any]):
    def __init__(self, graph: GraphLike, **kwargs: Any):
        super().__init__(graph, **kwargs)
        self.traversed_nodes: list[Any] = []
        self.initial_centrality = nx.betweenness_centrality(graph)

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        centrality = nx.betweenness_centrality(graph)
        candidate_nodes: list[tuple[Any, float]] = []

        for node in centrality:
            if node in self.initial_centrality and node not in self.traversed_nodes:
                candidate_nodes.append((node, (centrality[node] - self.initial_centrality[node])))

        candidate_nodes.sort(key = lambda x: x[1], reverse = True)

        if len(candidate_nodes) > 0:
            self.traversed_nodes.append(candidate_nodes[0][0])
            return True
        else:
            return False

    def current(self) -> Any:
        return self.traversed_nodes[-1]

    def back(self) -> None:
        try:
            self.traversed_nodes.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        return graph.has_node(self.current())

    def reset(self) -> None:
        self.traversed_nodes.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_nodes) > 1:
            node = self.traversed_nodes[-1]
            
            self.traversed_nodes.clear()
            self.traversed_nodes.append(node)

    def add(self, element: Any) -> None:
        self.traversed_nodes.append(element)

class CentralityEdgePerturbationHeuristic(PerturbationHeuristic[tuple[Any, Any]]):
    def __init__(self, graph: GraphLike, **kwargs: Any):
        super().__init__(graph, **kwargs)
        self.traversed_edges: list[tuple[Any, Any]] = []
        self.initial_centrality = nx.edge_betweenness_centrality(graph)

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        centrality = nx.edge_betweenness_centrality(graph)
        candidate_edges: list[tuple[tuple[Any, Any], float]] = []

        for edge in centrality:
            if edge in self.initial_centrality and edge not in self.traversed_edges:
                candidate_edges.append((edge, (centrality[edge] - self.initial_centrality[edge])))

        candidate_edges.sort(key = lambda x: x[1], reverse = True)

        if len(candidate_edges) > 0:
            self.traversed_edges.append(candidate_edges[0][0])
            return True
        else:
            return False

    def current(self) -> tuple[Any, Any]:
        return self.traversed_edges[-1]

    def back(self) -> None:
        try:
            self.traversed_edges.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        u, v = self.current()
        return graph.has_edge(u, v)

    def reset(self) -> None:
        self.traversed_edges.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_edges) > 1:
            edge = self.traversed_edges[-1]
            
            self.traversed_edges.clear()
            self.traversed_edges.append(edge)

    def add(self, element: tuple[Any, Any]) -> None:
        self.traversed_edges.append(element)

class ConnectedComponentsNodePerturbationHeuristic(PerturbationHeuristic[Any]):
    def __init__(self, graph: GraphLike, **kwargs: Any):
        super().__init__(graph, **kwargs)
        self.traversed_nodes: list[Any] = []

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        rng = get_rng()
        last_perturbed_node = None
        last_perturbed_graph = graph
        candidate_nodes = [n for n in list(graph.nodes) if n not in self.traversed_nodes]
        
        for perturbation in reversed(chain):
            for perturbation_type in node_perturbation_types:
                if perturbation_type in perturbation.changes:
                    node_dict = perturbation.changes[perturbation_type]
                    last_perturbed_node = node_dict[-1]['id']
                    last_perturbed_graph = perturbation.original_graph
                    break

        if last_perturbed_node is None:
            if len(candidate_nodes) > 0:
                self.traversed_nodes.append(candidate_nodes[0])
                return True
            else:
                return False

        component = nx.node_connected_component(last_perturbed_graph, last_perturbed_node)
        candidate_nodes = [n for n in candidate_nodes if n in component]

        if len(candidate_nodes) <= 0:
            candidate_nodes = [n for n in list(graph.nodes) if n not in self.traversed_nodes]

            if len(candidate_nodes) <= 0:
                return False

            self.traversed_nodes.append(rng.choice(candidate_nodes))
        else:
            node_distances = {n: node_shortest_path_distance(last_perturbed_node, n, last_perturbed_graph) for n in candidate_nodes}
            self.traversed_nodes.append(min(candidate_nodes, key = lambda n: node_distances[n]))
        return True

    def current(self) -> Any:
        return self.traversed_nodes[-1]

    def back(self) -> None:
        try:
            self.traversed_nodes.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        return graph.has_node(self.current())

    def reset(self) -> None:
        self.traversed_nodes.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_nodes) > 1:
            node = self.traversed_nodes[-1]
            
            self.traversed_nodes.clear()
            self.traversed_nodes.append(node)

    def add(self, element: Any) -> None:
        self.traversed_nodes.append(element)

class ConnectedComponentsEdgePerturbationHeuristic(PerturbationHeuristic[tuple[Any, Any]]):
    def __init__(self, graph: GraphLike, **kwargs: Any):
        super().__init__(graph, **kwargs)
        self.traversed_edges: list[tuple[Any, Any]] = []

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        rng = get_rng()
        last_perturbed_edge = None
        last_perturbed_graph = graph
        candidate_edges = [e for e in list(graph.edges) if e not in self.traversed_edges]
        
        for perturbation in reversed(chain):
            for perturbation_type in edge_perturbation_types:
                if perturbation_type in perturbation.changes:
                    edge_dict = perturbation.changes[perturbation_type]
                    last_perturbed_edge = (edge_dict[-1]['u'], edge_dict[-1]['v'])
                    last_perturbed_graph = perturbation.original_graph
                    break

        if last_perturbed_edge is None:
            if len(candidate_edges) > 0:
                self.traversed_edges.append(candidate_edges[0])
                return True
            else:
                return False

        component = nx.node_connected_component(last_perturbed_graph, last_perturbed_edge[0])
        candidate_edges = [e for e in candidate_edges if e[0] in component and e[1] in component]
        
        if len(candidate_edges) <= 0:
            candidate_edges = [e for e in list(graph.edges) if e not in self.traversed_edges]

            if len(candidate_edges) <= 0:
                return False

            self.traversed_edges.append(rng.choice(candidate_edges))
        else:
            edge_distances = {e: edge_shortest_path_distance(last_perturbed_edge, e, last_perturbed_graph) for e in candidate_edges}
            self.traversed_edges.append(min(candidate_edges, key = lambda e: edge_distances[e]))
        return True

    def current(self) -> tuple[Any, Any]:
        return self.traversed_edges[-1]

    def back(self) -> None:
        try:
            self.traversed_edges.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        u, v = self.current()
        return graph.has_edge(u, v)

    def reset(self) -> None:
        self.traversed_edges.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_edges) > 1:
            edge = self.traversed_edges[-1]
            
            self.traversed_edges.clear()
            self.traversed_edges.append(edge)

    def add(self, element: tuple[Any, Any]) -> None:
        self.traversed_edges.append(element)

class RandomNodePerturbationHeuristic(PerturbationHeuristic[Any]):
    def __init__(self, graph: GraphLike, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)
        self.traversed_nodes: list[Any] = []

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        rng = get_rng()
        candidate_nodes = sorted([n for n in list(graph.nodes) if n not in self.traversed_nodes])

        if len(candidate_nodes) > 0:
            self.traversed_nodes.append(rng.choice(candidate_nodes))
            return True
        else:
            return False
 
    def current(self) -> Any:
        return self.traversed_nodes[-1]

    def back(self) -> None:
        try:
            self.traversed_nodes.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        return graph.has_node(self.current())

    def reset(self) -> None:
        self.traversed_nodes.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_nodes) > 1:
            node = self.traversed_nodes[-1]

            self.traversed_nodes.clear()
            self.traversed_nodes.append(node)

    def add(self, element: Any) -> None:
        self.traversed_nodes.append(element)

class RandomEdgePerturbationHeuristic(PerturbationHeuristic[tuple[Any, Any]]):
    def __init__(self, graph: GraphLike, **kwargs: Any) -> None:
        super().__init__(graph, **kwargs)
        self.traversed_edges: list[tuple[Any, Any]] = []

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        rng = get_rng()
        candidate_edges = sorted([e for e in list(graph.edges) if e not in self.traversed_edges], key = lambda x: x[0])

        if len(candidate_edges) > 0:
            self.traversed_edges.append(rng.choice(candidate_edges))
            return True
        else:
            return False
            
    def current(self) -> tuple[Any, Any]:
        return self.traversed_edges[-1]

    def back(self) -> None:
        try:
            self.traversed_edges.pop()
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        u, v = self.current()
        return graph.has_edge(u, v)

    def reset(self) -> None:
        self.traversed_edges.clear()

    def soft_reset(self) -> None:
        if len(self.traversed_edges) > 1:
            edge = self.traversed_edges[-1]
            
            self.traversed_edges.clear()
            self.traversed_edges.append(edge)

    def add(self, element: tuple[Any, Any]) -> None:
        self.traversed_edges.append(element)

class MCTSPerturbationHeuristic(PerturbationHeuristic[AppliedPerturbation]):
    def __init__(
        self,
        graph: GraphLike,
        labeling_functions: list[LabelingFunction],
        expansion_heuristics: dict[Perturbation, PerturbationHeuristic[Any]],
        chain_type: type[PerturbationChain],
        max_length: int = 4,
        max_training_iterations: int = 100,
        mcts_exploration_param: float = sqrt(2.0),
        visualize_tree: bool = False,
        **kwargs: Any
    ) -> None:
        super().__init__(graph, **kwargs)

        self.graph = graph
        self.chain_type = chain_type
        self.labeling_functions = labeling_functions

        self.max_length = max_length
        self.max_training_iterations = max_training_iterations

        self.tree = MCTSTree(
            None,
            self.chain_type([]),
            self.chain_type,
            expansion_heuristics,
            graph,
            mcts_exploration_param
        )
        self.chains = self._train_tree(self.tree)
        self.traversed_nodes: dict[int, list[MCTSTree]] = {}

        if 'print_chains' in kwargs and kwargs['print_chains'] == True:
            print(f'Found {len(self.chains)} chains during training{":" if len(self.chains) > 0 else "."}')

            if len(self.chains) > 0:
                print(self.chains)

        if visualize_tree:
            self._visualize_tree(self.tree)

    def get_found_chains(self) -> set[PerturbationChain]:
        return self.chains

    def _train_tree(self, tree: MCTSTree) -> set[PerturbationChain]:
        rng = get_rng()
        chains: set[PerturbationChain] = set()
        
        for _ in range(self.max_training_iterations):
            node = tree
            
            while not node.is_leaf() and node.is_expanded():
                node = node.best_child()
        
            if not node.is_leaf() and not node.is_expanded():
                node.expand()

            if len(node.children) > 0:
                node = node.children[-1]

            valid_chain = node.simulate(
                self.graph,
                self.labeling_functions,
                rng.randint(2, self.max_length),
                chains
            )
            node.backpropagate(valid_chain)
        return chains

    def _visualize_tree(self, tree: MCTSTree) -> None:
        output_dir = Path(os.getcwd()) / Path('visualizations')
        
        if not os.path.isdir(output_dir):
            print('Creating visualizations directory...')
            os.makedirs(output_dir, exist_ok = True)
        else:
            print('Clearing existing visualizations directory...')
            
            for _, _, filenames in os.walk(output_dir):
                for filename in filenames:
                    os.remove(output_dir / Path(filename))
        
        dot = graphviz.Graph(f'MCTS_{datetime.now().strftime("%Y%m%d_%H%M%S")}', format = 'png')
        tree.visualize(dot)
        dot.render(directory = 'visualizations')

    def _check_valid_perturbation(self, graph: GraphLike, perturbation: AppliedPerturbation) -> bool:
        return perturbation.heuristic.current_in_graph(graph)

    def next(self, graph: GraphLike, chain: PerturbationChain) -> bool:
        node = self.tree

        for perturbation in chain:
            for child in node.children:
                if perturbation == child.chain[-1]:
                    node = child

        candidate_nodes = [
            child for child in node.children
            if self._check_valid_perturbation(graph, child.chain[-1])
        ]

        if len(chain) in self.traversed_nodes:
            candidate_nodes = [
                child for child in candidate_nodes if child not in self.traversed_nodes[len(chain)]
            ]

        if len(candidate_nodes) < 1:
            return False

        candidate_nodes.sort(key = lambda c: c.num_simulations, reverse = True)
        selected_node = candidate_nodes[0]

        if len(chain) in self.traversed_nodes:
            self.traversed_nodes[len(chain)].append(selected_node)
        else:
            self.traversed_nodes[len(chain)] = [selected_node]
        return True

    def current(self) -> AppliedPerturbation:
        return self.traversed_nodes[max(self.traversed_nodes.keys())][-1].chain[-1]

    def back(self) -> None:
        try:
            current = max(self.traversed_nodes.keys())
            self.traversed_nodes[current].pop()

            if len(self.traversed_nodes[current]) <= 0:
                self.traversed_nodes.pop(current)
        except IndexError:
            pass

    def current_in_graph(self, graph: GraphLike) -> bool:
        return self._check_valid_perturbation(graph, self.current())

    def reset(self) -> None:
        self.traversed_nodes = {}

    def soft_reset(self) -> None:
        items = list(self.traversed_nodes.items())
        
        if len(items) > 1:
            items.sort(key = lambda i: i[0])
            last_item = (items[-1][0], items[-1][1][-1])
            self.traversed_nodes = {last_item[0]: [last_item[1]]}

    def add(self, element: AppliedPerturbation) -> None:
        raise NotImplementedError('Method is not implemented for this class.')

_heuristic_types: dict[str, type[PerturbationHeuristic[Any]]] = {
    'natural_order_node': NaturalOrderNodePerturbationHeuristic,
    'natural_order_edge': NaturalOrderEdgePerturbationHeuristic,
    'random_node': RandomNodePerturbationHeuristic,
    'random_edge': RandomEdgePerturbationHeuristic,
    'proximity_node': ProximityNodePerturbationHeuristic,
    'proximity_edge': ProximityEdgePerturbationHeuristic,
    'centrality_node': CentralityNodePerturbationHeuristic,
    'centrality_edge': CentralityEdgePerturbationHeuristic,
    'connected_components_node': ConnectedComponentsNodePerturbationHeuristic,
    'connected_components_edge': ConnectedComponentsEdgePerturbationHeuristic
}

def build_heuristic(
    name: str,
    graph: GraphLike,
    **kwargs: Any
) -> PerturbationHeuristic[Any]:
    return _heuristic_types[name](graph, **kwargs)