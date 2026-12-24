# Traffic Simulation Framework

A comprehensive, extensible traffic simulation and planning tool designed to model complex transportation networks and traffic patterns. This framework combines advanced traffic modeling with reinforcement learning capabilities and interactive visualization tools.

## Implemented Features

### Core Components
- **Advanced Simulation Engine**
  - Time step management with variable granularity
  - Flow computation and congestion modeling
  - Network equilibrium solvers
  - Real-time state management

- **Intelligent Agent System**
  - Heterogeneous driver agents with customizable preferences
  - Route choice behavior modeling
  - Historical route memory and learning
  - Population management and scaling

- **Network Management**
  - Graph-based network representation
  - Dynamic capacity adjustment
  - Real-time network state tracking
  - Efficient path computation algorithms

### Advanced Features
- **Reinforcement Learning Integration**
  - Deep Deterministic Policy Gradient (DDPG) implementation
  - Soft Actor-Critic (SAC) algorithm
  - Policy optimization frameworks
  - Custom reward shaping
  - Training visualization and monitoring

- **Interactive Visualization**
  - 3D network rendering
  - Real-time traffic flow visualization
  - Interactive analysis tools
  - Custom visualization layouts
  - Performance metrics display

- **Web Dashboard**
  - React-based interactive interface
  - Real-time simulation controls
  - Advanced parameter configuration
  - Results visualization and export
  - Network state monitoring

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/traffic-sim.git
cd traffic-sim
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
traffic_sim/
├── core/                 # Core simulation engine
│   ├── simulation.py     # Main simulation logic
│   └── equilibrium.py    # Network equilibrium solvers
├── agents/              # Agent behavior models
│   ├── driver.py        # Driver agent implementation
│   └── population.py    # Population management
├── network/            # Network representation
│   └── graph.py        # Network graph implementation
├── learning/           # ML and RL components
│   ├── advanced_rl.py  # Advanced RL algorithms
│   ├── deep_rl.py      # Deep learning integration
│   ├── ppo_agent.py    # PPO implementation
│   └── rl_agent.py     # Base RL agent
├── visualization/      # Visualization tools
│   ├── network_viz.py  # Basic network visualization
│   ├── advanced_viz.py # Advanced visualization features
│   └── interactive_viz.py # Interactive components
├── web/               # Web interface
│   ├── app.py         # Flask backend
│   ├── static/        # Frontend assets
│   │   └── js/        # React components
│   └── templates/     # HTML templates
├── utils/             # Utility functions
└── tests/             # Comprehensive test suite
```

## Usage Examples

### Basic Simulation
```python
from traffic_sim.core.simulation import TrafficSimulation
from traffic_sim.network.graph import RoadNetwork

# Initialize network and simulation
network = RoadNetwork()
network.load_from_file("network_config.json")
sim = TrafficSimulation(network)

# Run simulation
sim.run(steps=1000)
```

### Using Reinforcement Learning
```python
from traffic_sim.learning.advanced_rl import DDPGAgent
from traffic_sim.core.simulation import TrafficSimulation

# Initialize RL agent
agent = DDPGAgent(state_dim=24, action_dim=4)
sim = TrafficSimulation()

# Training loop
for episode in range(1000):
    state = sim.reset()
    while not sim.done:
        action = agent.select_action(state)
        next_state, reward, done, _ = sim.step(action)
        agent.train(state, action, reward, next_state, done)
```

### Web Interface
```bash
# Start the web server
python -m traffic_sim.web.app
```
Then navigate to `http://localhost:5000` to access the interactive dashboard.

## Visualization

The framework provides multiple visualization options:

1. **Network Visualization**: Basic network structure and flow visualization
2. **Interactive 3D View**: Real-time 3D rendering of traffic patterns
3. **Analysis Tools**: Performance metrics and statistical analysis
4. **Web Dashboard**: Comprehensive web-based visualization and control

## Testing

Run the comprehensive test suite:
```bash
pytest traffic_sim/tests/
```

For coverage report:
```bash
pytest --cov=traffic_sim tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

Source-available, not open source: free for noncommercial use, no AI training, and no rights for Anthropic, OpenAI, Google or Meta. See [LICENSE](LICENSE). Versions published before this change stay under the MIT License.