"""
Reinforcement learning module for traffic simulation.
"""
from typing import Dict, List, Tuple, Optional
import numpy as np
from ..network.graph import TrafficNetwork

class RouteQLearningAgent:
    """Q-learning agent for route choice optimization."""
    
    def __init__(self,
                 origin: int,
                 destination: int,
                 learning_rate: float = 0.1,
                 discount_factor: float = 0.95,
                 epsilon: float = 0.1):
        """Initialize Q-learning agent.
        
        Args:
            origin: Origin node ID
            destination: Destination node ID
            learning_rate: Learning rate for Q-value updates
            discount_factor: Future reward discount factor
            epsilon: Exploration probability
        """
        self.origin = origin
        self.destination = destination
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        
        self.q_values: Dict[Tuple[int, int], float] = {}  # (current_node, next_node) -> value
        self.visit_counts: Dict[Tuple[int, int], int] = {}  # (current_node, next_node) -> count
    
    def get_state_key(self, node: int, time_period: Optional[int] = None) -> Tuple:
        """Create a state key for the Q-table.
        
        Args:
            node: Current node ID
            time_period: Optional time period index
            
        Returns:
            Tuple representing the state
        """
        if time_period is not None:
            return (node, time_period)
        return (node,)
    
    def get_action_value(self, state_key: Tuple, next_node: int) -> float:
        """Get Q-value for a state-action pair.
        
        Args:
            state_key: State tuple
            next_node: Next node ID to move to
            
        Returns:
            Q-value for the state-action pair
        """
        return self.q_values.get((state_key, next_node), 0.0)
    
    def choose_action(self, 
                     current_node: int,
                     available_nodes: List[int],
                     network: TrafficNetwork,
                     time_period: Optional[int] = None) -> int:
        """Choose next node using epsilon-greedy policy.
        
        Args:
            current_node: Current node ID
            available_nodes: List of possible next nodes
            network: TrafficNetwork instance
            time_period: Optional time period index
            
        Returns:
            Chosen next node ID
        """
        if not available_nodes:
            return -1
            
        # Explore with probability epsilon
        if np.random.random() < self.epsilon:
            return np.random.choice(available_nodes)
        
        # Otherwise choose best action
        state_key = self.get_state_key(current_node, time_period)
        action_values = [self.get_action_value(state_key, next_node) 
                        for next_node in available_nodes]
        
        # Break ties randomly
        max_value = max(action_values)
        best_actions = [node for node, value in zip(available_nodes, action_values)
                       if value == max_value]
        
        return np.random.choice(best_actions)
    
    def update(self,
              current_node: int,
              next_node: int,
              reward: float,
              done: bool,
              next_available_nodes: List[int],
              time_period: Optional[int] = None):
        """Update Q-values based on experience.
        
        Args:
            current_node: Current node ID
            next_node: Chosen next node ID
            reward: Immediate reward received
            done: Whether episode is finished
            next_available_nodes: Available nodes from next_node
            time_period: Optional time period index
        """
        current_state = self.get_state_key(current_node, time_period)
        next_state = self.get_state_key(next_node, time_period)
        
        # Update visit count
        self.visit_counts[(current_state, next_node)] = \
            self.visit_counts.get((current_state, next_node), 0) + 1
        
        # Get current Q-value
        current_q = self.get_action_value(current_state, next_node)
        
        # Compute next state's maximum Q-value
        if done or not next_available_nodes:
            max_next_q = 0.0
        else:
            next_q_values = [self.get_action_value(next_state, node) 
                           for node in next_available_nodes]
            max_next_q = max(next_q_values)
        
        # Q-learning update
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        
        self.q_values[(current_state, next_node)] = new_q
    
    def get_policy(self, network: TrafficNetwork) -> Dict[int, List[float]]:
        """Get current policy as probability distributions over actions.
        
        Args:
            network: TrafficNetwork instance
            
        Returns:
            Dictionary mapping node IDs to action probability distributions
        """
        policy = {}
        
        for node in network.graph.nodes():
            neighbors = list(network.graph.neighbors(node))
            if not neighbors:
                continue
                
            state_key = self.get_state_key(node)
            q_values = [self.get_action_value(state_key, next_node) 
                       for next_node in neighbors]
            
            # Convert to probabilities using softmax
            q_values = np.array(q_values)
            exp_q = np.exp(q_values - np.max(q_values))  # Subtract max for numerical stability
            probabilities = exp_q / exp_q.sum()
            
            policy[node] = list(probabilities)
            
        return policy
    
    def decay_epsilon(self, decay_rate: float = 0.995):
        """Decay exploration rate.
        
        Args:
            decay_rate: Rate at which to decay epsilon
        """
        self.epsilon = max(0.01, self.epsilon * decay_rate)
    
    def get_confidence(self, state_key: Tuple, action: int) -> float:
        """Get confidence in Q-value based on visit count.
        
        Args:
            state_key: State tuple
            action: Action (next node)
            
        Returns:
            Confidence score between 0 and 1
        """
        visits = self.visit_counts.get((state_key, action), 0)
        return 1.0 - np.exp(-visits / 10.0)  # Exponential approach to 1.0 