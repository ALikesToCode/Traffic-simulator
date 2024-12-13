"""
Web interface backend for traffic simulation.
"""
from flask import Flask, jsonify, request, render_template
from flask_socketio import SocketIO, emit
import json
import numpy as np
from ..network.graph import TrafficNetwork
from ..core.simulation import SimulationEngine
from ..agents.population import DriverPopulation
from ..learning.policy_optimizer import TollOptimizer, SignalOptimizer

app = Flask(__name__)
socketio = SocketIO(app)

# Global state
network = None
simulation = None
population = None
toll_optimizer = None
signal_optimizer = None

@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html')

@app.route('/api/network/create', methods=['POST'])
def create_network():
    """Create a new network from JSON specification."""
    data = request.json
    
    global network, simulation, population, toll_optimizer, signal_optimizer
    
    # Create network
    network = TrafficNetwork()
    
    # Add nodes
    for node in data['nodes']:
        network.add_node(
            node['id'],
            pos=(node.get('x', 0), node.get('y', 0)),
            **node.get('attributes', {})
        )
    
    # Add edges
    for edge in data['edges']:
        network.add_edge(
            edge['from'],
            edge['to'],
            capacity=edge.get('capacity', 1000),
            free_flow_time=edge.get('free_flow_time', 10),
            **edge.get('attributes', {})
        )
    
    # Initialize other components
    simulation = SimulationEngine(network)
    population = DriverPopulation()
    toll_optimizer = TollOptimizer(network, simulation)
    signal_optimizer = SignalOptimizer(network, simulation)
    
    return jsonify({'status': 'success'})

@app.route('/api/network/state')
def get_network_state():
    """Get current network state."""
    if network is None:
        return jsonify({'error': 'Network not initialized'})
    
    # Collect node data
    nodes = []
    for node_id in network.graph.nodes():
        node_data = network.graph.nodes[node_id]
        nodes.append({
            'id': node_id,
            'x': node_data.get('pos', (0, 0))[0],
            'y': node_data.get('pos', (0, 0))[1],
            'attributes': {k: v for k, v in node_data.items() if k != 'pos'}
        })
    
    # Collect edge data
    edges = []
    for u, v, data in network.graph.edges(data=True):
        edges.append({
            'from': u,
            'to': v,
            'flow': data['current_flow'],
            'capacity': data['capacity'],
            'travel_time': network.get_travel_time(u, v),
            'attributes': {
                k: v for k, v in data.items() 
                if k not in ['current_flow', 'capacity', 'free_flow_time']
            }
        })
    
    return jsonify({
        'nodes': nodes,
        'edges': edges
    })

@app.route('/api/simulation/step', methods=['POST'])
def step_simulation():
    """Advance simulation by one step."""
    if simulation is None:
        return jsonify({'error': 'Simulation not initialized'})
    
    metrics = simulation.step()
    
    # Emit network state update through WebSocket
    socketio.emit('network_update', get_network_state().json)
    
    return jsonify(metrics)

@app.route('/api/simulation/run', methods=['POST'])
def run_simulation():
    """Run simulation for specified duration."""
    if simulation is None:
        return jsonify({'error': 'Simulation not initialized'})
    
    data = request.json
    duration = data.get('duration', 60.0)
    
    metrics_history = simulation.run_until(duration)
    
    # Emit final network state
    socketio.emit('network_update', get_network_state().json)
    
    return jsonify({'metrics': metrics_history})

@app.route('/api/optimization/tolls', methods=['POST'])
def optimize_tolls():
    """Optimize toll values."""
    if toll_optimizer is None:
        return jsonify({'error': 'Optimizer not initialized'})
    
    data = request.json
    target_edges = data.get('target_edges', [])
    objective = data.get('objective', 'system_time')
    constraints = data.get('constraints', {})
    
    optimal_tolls = toll_optimizer.optimize_tolls(
        target_edges,
        objective=objective,
        constraints=constraints
    )
    
    return jsonify({'tolls': optimal_tolls})

@app.route('/api/optimization/signals', methods=['POST'])
def optimize_signals():
    """Optimize signal timings."""
    if signal_optimizer is None:
        return jsonify({'error': 'Optimizer not initialized'})
    
    data = request.json
    intersections = data.get('intersections', [])
    period_length = data.get('period_length', 120.0)
    min_green = data.get('min_green', 20.0)
    
    timing_plan = signal_optimizer.optimize_signals(
        intersections,
        period_length=period_length,
        min_green=min_green
    )
    
    return jsonify({'timing_plan': timing_plan})

@socketio.on('connect')
def handle_connect():
    """Handle WebSocket connection."""
    print('Client connected')
    if network is not None:
        emit('network_update', get_network_state().json)

@socketio.on('disconnect')
def handle_disconnect():
    """Handle WebSocket disconnection."""
    print('Client disconnected')

if __name__ == '__main__':
    socketio.run(app, debug=True) 