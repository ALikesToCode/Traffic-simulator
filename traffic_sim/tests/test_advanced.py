"""
Tests for advanced features: learning, optimization, and visualization.
"""
import pytest
import numpy as np
import matplotlib.pyplot as plt
from traffic_sim.network.graph import TrafficNetwork
from traffic_sim.core.simulation import SimulationEngine
from traffic_sim.learning.rl_agent import RouteQLearningAgent
from traffic_sim.learning.policy_optimizer import TollOptimizer, SignalOptimizer
from traffic_sim.visualization.network_viz import NetworkVisualizer

def create_test_network():
    """Create a simple test network."""
    network = TrafficNetwork()
    
    # Create a grid network
    for i in range(9):  # 3x3 grid
        network.add_node(i)
    
    # Add horizontal edges
    for i in range(0, 9, 3):
        for j in range(2):
            network.add_edge(i+j, i+j+1, capacity=1000, free_flow_time=10)
    
    # Add vertical edges
    for i in range(6):
        network.add_edge(i, i+3, capacity=1000, free_flow_time=10)
    
    return network

def test_rl_agent():
    """Test Q-learning agent functionality."""
    network = create_test_network()
    agent = RouteQLearningAgent(origin=0, destination=8)
    
    # Test initial exploration
    current_node = agent.origin
    path = [current_node]
    
    while current_node != agent.destination and len(path) < 10:
        neighbors = list(network.graph.neighbors(current_node))
        next_node = agent.choose_action(current_node, neighbors, network)
        assert next_node in neighbors
        
        # Update Q-values
        reward = -network.get_travel_time(current_node, next_node)
        next_neighbors = list(network.graph.neighbors(next_node))
        agent.update(current_node, next_node, reward, False, next_neighbors)
        
        current_node = next_node
        path.append(current_node)
    
    # Check that Q-values exist and are updated
    assert len(agent.q_values) > 0
    assert len(agent.visit_counts) > 0

def test_toll_optimization():
    """Test toll optimization functionality."""
    network = create_test_network()
    simulation = SimulationEngine(network)
    optimizer = TollOptimizer(network, simulation)
    
    # Add some demand
    simulation.set_od_demand(0, 8, 1000)
    
    # Test toll optimization
    target_edges = [(0, 1), (1, 2)]  # Optimize tolls for these edges
    optimal_tolls = optimizer.optimize_tolls(
        target_edges,
        objective='system_time',
        constraints={'max_total_toll': 50.0}
    )
    
    assert len(optimal_tolls) == len(target_edges)
    for toll in optimal_tolls.values():
        assert 0 <= toll <= 50.0

def test_signal_optimization():
    """Test signal timing optimization."""
    network = create_test_network()
    simulation = SimulationEngine(network)
    optimizer = SignalOptimizer(network, simulation)
    
    # Test signal optimization for central intersection
    intersections = [4]  # Center of 3x3 grid
    timing_plan = optimizer.optimize_signals(
        intersections,
        period_length=120.0,
        min_green=20.0
    )
    
    assert len(timing_plan) == len(intersections)
    for node, plan in timing_plan.items():
        assert 'cycle_length' in plan
        assert 'green_times' in plan
        assert sum(plan['green_times'].values()) == pytest.approx(plan['cycle_length'])

def test_network_visualization():
    """Test network visualization functionality."""
    network = create_test_network()
    visualizer = NetworkVisualizer(network)
    
    # Test basic network plotting
    ax = visualizer.plot_network()
    assert isinstance(ax, plt.Axes)
    plt.close()
    
    # Test metrics plotting
    metrics = [
        {
            'time': t,
            'total_flow': 100 * t,
            'total_travel_time': 1000 * t,
            'average_speed': 30
        }
        for t in range(5)
    ]
    
    fig = visualizer.plot_metrics(metrics)
    assert isinstance(fig, plt.Figure)
    plt.close()
    
    # Test path flow visualization
    path_flows = {
        (0, 1, 4, 7, 8): 500,
        (0, 3, 6, 7, 8): 300
    }
    
    fig = visualizer.plot_path_flows((0, 8), path_flows)
    assert isinstance(fig, plt.Figure)
    plt.close()

def test_learning_convergence():
    """Test that learning algorithms converge to reasonable solutions."""
    network = create_test_network()
    agent = RouteQLearningAgent(origin=0, destination=8)
    
    # Run multiple episodes
    n_episodes = 100
    path_lengths = []
    
    for _ in range(n_episodes):
        current_node = agent.origin
        path = [current_node]
        
        while current_node != agent.destination and len(path) < 10:
            neighbors = list(network.graph.neighbors(current_node))
            next_node = agent.choose_action(current_node, neighbors, network)
            
            reward = -network.get_travel_time(current_node, next_node)
            next_neighbors = list(network.graph.neighbors(next_node))
            agent.update(current_node, next_node, reward, False, next_neighbors)
            
            current_node = next_node
            path.append(current_node)
        
        path_lengths.append(len(path))
        agent.decay_epsilon()
    
    # Check that paths generally get shorter
    early_paths = np.mean(path_lengths[:10])
    late_paths = np.mean(path_lengths[-10:])
    assert late_paths <= early_paths

def test_policy_optimization_constraints():
    """Test that policy optimization respects constraints."""
    network = create_test_network()
    simulation = SimulationEngine(network)
    toll_optimizer = TollOptimizer(network, simulation)
    
    # Add demand
    simulation.set_od_demand(0, 8, 1000)
    
    # Test toll optimization with constraints
    target_edges = [(0, 1), (1, 2)]
    max_toll = 30.0
    optimal_tolls = toll_optimizer.optimize_tolls(
        target_edges,
        constraints={'max_total_toll': max_toll}
    )
    
    # Check that total toll doesn't exceed constraint
    total_toll = sum(optimal_tolls.values())
    assert total_toll <= max_toll + 1e-6  # Allow for numerical precision

def test_visualization_consistency():
    """Test that visualization maintains consistency across updates."""
    network = create_test_network()
    visualizer = NetworkVisualizer(network)
    
    # Plot network multiple times and check node positions remain consistent
    ax1 = visualizer.plot_network()
    pos1 = visualizer.pos.copy()
    plt.close()
    
    ax2 = visualizer.plot_network()
    pos2 = visualizer.pos
    plt.close()
    
    # Positions should be identical
    for node in network.graph.nodes():
        assert np.allclose(pos1[node], pos2[node]) 