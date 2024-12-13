"""
Tests for the network module.
"""
import pytest
from traffic_sim.network.graph import TrafficNetwork

def test_network_creation():
    """Test basic network creation and properties."""
    network = TrafficNetwork()
    assert network.graph.number_of_nodes() == 0
    assert network.graph.number_of_edges() == 0

def test_add_node():
    """Test adding nodes to the network."""
    network = TrafficNetwork()
    network.add_node(1, name="Intersection A")
    network.add_node(2, name="Intersection B")
    
    assert network.graph.number_of_nodes() == 2
    assert network.graph.nodes[1]["name"] == "Intersection A"

def test_add_edge():
    """Test adding edges to the network."""
    network = TrafficNetwork()
    network.add_node(1)
    network.add_node(2)
    
    network.add_edge(1, 2, capacity=1000, free_flow_time=10)
    
    assert network.graph.number_of_edges() == 1
    edge_data = network.graph[1][2]
    assert edge_data["capacity"] == 1000
    assert edge_data["free_flow_time"] == 10
    assert edge_data["current_flow"] == 0.0

def test_travel_time():
    """Test travel time calculation using BPR function."""
    network = TrafficNetwork()
    network.add_node(1)
    network.add_node(2)
    
    network.add_edge(1, 2, capacity=1000, free_flow_time=10)
    
    # Test free flow conditions
    assert network.get_travel_time(1, 2) == 10
    
    # Test congested conditions
    network.update_edge_flow(1, 2, 1000)  # flow = capacity
    congested_time = network.get_travel_time(1, 2)
    assert congested_time > 10  # Travel time should increase under congestion

def test_shortest_path():
    """Test shortest path calculation."""
    network = TrafficNetwork()
    
    # Create a simple network
    for i in range(1, 5):
        network.add_node(i)
    
    # Add edges to form a path: 1 -> 2 -> 3 -> 4
    network.add_edge(1, 2, capacity=1000, free_flow_time=10)
    network.add_edge(2, 3, capacity=1000, free_flow_time=10)
    network.add_edge(3, 4, capacity=1000, free_flow_time=10)
    # Add a direct but slower path: 1 -> 4
    network.add_edge(1, 4, capacity=1000, free_flow_time=40)
    
    path = network.get_shortest_path(1, 4)
    assert path == [1, 2, 3, 4]  # Should take the shorter path through intermediate nodes

def test_network_stats():
    """Test network statistics calculation."""
    network = TrafficNetwork()
    
    # Create a simple network
    network.add_node(1)
    network.add_node(2)
    network.add_edge(1, 2, capacity=1000, free_flow_time=10)
    network.update_edge_flow(1, 2, 500)
    
    stats = network.get_network_stats()
    assert stats["num_nodes"] == 2
    assert stats["num_edges"] == 1
    assert stats["total_capacity"] == 1000
    assert stats["total_flow"] == 500 