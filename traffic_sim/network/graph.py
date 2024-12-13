"""
Network representation module for traffic simulation.
"""
import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional

class TrafficNetwork:
    """A class representing the traffic network with nodes and edges."""
    
    def __init__(self):
        """Initialize an empty traffic network."""
        self.graph = nx.DiGraph()
        self.edge_attributes = {}
        
    def add_node(self, node_id: int, **attrs) -> None:
        """Add a node to the network.
        
        Args:
            node_id: Unique identifier for the node
            **attrs: Additional node attributes
        """
        self.graph.add_node(node_id, **attrs)
        
    def add_edge(self, 
                 from_node: int, 
                 to_node: int, 
                 capacity: float,
                 free_flow_time: float,
                 **attrs) -> None:
        """Add a directed edge to the network.
        
        Args:
            from_node: Source node ID
            to_node: Target node ID
            capacity: Road capacity (vehicles per hour)
            free_flow_time: Travel time under free flow conditions
            **attrs: Additional edge attributes
        """
        edge_attrs = {
            'capacity': capacity,
            'free_flow_time': free_flow_time,
            'current_flow': 0.0,
            **attrs
        }
        self.graph.add_edge(from_node, to_node, **edge_attrs)
        
    def get_travel_time(self, from_node: int, to_node: int) -> float:
        """Calculate current travel time on an edge using BPR function.
        
        Args:
            from_node: Source node ID
            to_node: Target node ID
            
        Returns:
            Current travel time on the edge
        """
        edge_data = self.graph[from_node][to_node]
        flow = edge_data['current_flow']
        capacity = edge_data['capacity']
        free_flow_time = edge_data['free_flow_time']
        
        # BPR function parameters
        alpha = 0.15
        beta = 4.0
        
        # Calculate travel time using BPR function
        return free_flow_time * (1 + alpha * (flow/capacity)**beta)
    
    def update_edge_flow(self, from_node: int, to_node: int, flow: float) -> None:
        """Update the current flow on an edge.
        
        Args:
            from_node: Source node ID
            to_node: Target node ID
            flow: New flow value
        """
        self.graph[from_node][to_node]['current_flow'] = flow
        
    def get_shortest_path(self, 
                         origin: int, 
                         destination: int,
                         weight: str = 'free_flow_time') -> List[int]:
        """Find the shortest path between two nodes.
        
        Args:
            origin: Start node ID
            destination: End node ID
            weight: Edge attribute to use as weight
            
        Returns:
            List of node IDs representing the shortest path
        """
        try:
            path = nx.shortest_path(
                self.graph, 
                origin, 
                destination, 
                weight=weight
            )
            return path
        except nx.NetworkXNoPath:
            return []
            
    def get_network_stats(self) -> Dict:
        """Get basic network statistics.
        
        Returns:
            Dictionary containing network statistics
        """
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'total_capacity': sum(d['capacity'] for _, _, d in self.graph.edges(data=True)),
            'total_flow': sum(d['current_flow'] for _, _, d in self.graph.edges(data=True))
        } 