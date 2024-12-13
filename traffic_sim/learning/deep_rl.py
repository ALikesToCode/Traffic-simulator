"""
Deep reinforcement learning module for traffic simulation.
"""
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
import random
from ..network.graph import TrafficNetwork

Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])

class DQNNetwork(nn.Module):
    """Deep Q-Network architecture."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        """Initialize DQN network.
        
        Args:
            state_dim: Input state dimension
            action_dim: Number of possible actions
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            x: Input tensor
            
        Returns:
            Q-values for each action
        """
        return self.network(x)

class ReplayBuffer:
    """Experience replay buffer for DQN."""
    
    def __init__(self, capacity: int = 10000):
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, experience: Experience):
        """Add experience to buffer.
        
        Args:
            experience: Experience tuple to add
        """
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> List[Experience]:
        """Sample random batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            List of sampled experiences
        """
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self) -> int:
        return len(self.buffer)

class DQNAgent:
    """Deep Q-Network agent for route choice."""
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 0.001,
                 gamma: float = 0.99,
                 epsilon: float = 0.1,
                 target_update: int = 10,
                 batch_size: int = 32):
        """Initialize DQN agent.
        
        Args:
            state_dim: State space dimension
            action_dim: Action space dimension
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon: Exploration probability
            target_update: Target network update frequency
            batch_size: Training batch size
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.policy_net = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.memory = ReplayBuffer()
        
        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.target_update = target_update
        self.steps = 0
    
    def select_action(self, state: np.ndarray) -> int:
        """Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            
        Returns:
            Selected action index
        """
        if random.random() < self.epsilon:
            return random.randrange(self.policy_net.network[-1].out_features)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.max(1)[1].item()
    
    def update(self):
        """Update network weights using sampled experiences."""
        if len(self.memory) < self.batch_size:
            return
        
        experiences = self.memory.sample(self.batch_size)
        batch = Experience(*zip(*experiences))
        
        state_batch = torch.FloatTensor(batch.state).to(self.device)
        action_batch = torch.LongTensor(batch.action).to(self.device)
        reward_batch = torch.FloatTensor(batch.reward).to(self.device)
        next_state_batch = torch.FloatTensor(batch.next_state).to(self.device)
        done_batch = torch.FloatTensor(batch.done).to(self.device)
        
        # Compute current Q values
        current_q_values = self.policy_net(state_batch).gather(1, action_batch.unsqueeze(1))
        
        # Compute target Q values
        with torch.no_grad():
            next_q_values = self.target_net(next_state_batch).max(1)[0]
            target_q_values = reward_batch + (1 - done_batch) * self.gamma * next_q_values
        
        # Compute loss and update
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

class ActorCritic(nn.Module):
    """Actor-Critic network architecture."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        """Initialize Actor-Critic network.
        
        Args:
            state_dim: Input state dimension
            action_dim: Number of possible actions
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        # Actor network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic network
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through both networks.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (action probabilities, state value)
        """
        return self.actor(x), self.critic(x)

class A2CAgent:
    """Advantage Actor-Critic agent for route choice."""
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 0.001,
                 gamma: float = 0.99):
        """Initialize A2C agent.
        
        Args:
            state_dim: State space dimension
            action_dim: Action space dimension
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        self.gamma = gamma
    
    def select_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """Select action using current policy.
        
        Args:
            state: Current state
            
        Returns:
            Tuple of (selected action, action log probability, state value)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action_probs, state_value = self.network(state_tensor)
        
        # Sample action from probability distribution
        action_dist = torch.distributions.Categorical(action_probs)
        action = action_dist.sample()
        
        return (
            action.item(),
            action_dist.log_prob(action).item(),
            state_value.item()
        )
    
    def update(self, 
               states: List[np.ndarray],
               actions: List[int],
               rewards: List[float],
               next_states: List[np.ndarray],
               dones: List[bool]):
        """Update network using collected experiences.
        
        Args:
            states: List of states
            actions: List of actions
            rewards: List of rewards
            next_states: List of next states
            dones: List of done flags
        """
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        rewards_tensor = torch.FloatTensor(rewards).to(self.device)
        next_states_tensor = torch.FloatTensor(next_states).to(self.device)
        dones_tensor = torch.FloatTensor(dones).to(self.device)
        
        # Get current action probabilities and state values
        action_probs, state_values = self.network(states_tensor)
        
        # Get next state values
        with torch.no_grad():
            _, next_state_values = self.network(next_states_tensor)
            next_state_values = next_state_values.squeeze()
        
        # Compute returns and advantages
        returns = rewards_tensor + (1 - dones_tensor) * self.gamma * next_state_values
        advantages = returns - state_values.squeeze()
        
        # Compute action log probabilities
        action_dist = torch.distributions.Categorical(action_probs)
        log_probs = action_dist.log_prob(actions_tensor)
        
        # Compute losses
        actor_loss = -(log_probs * advantages.detach()).mean()
        critic_loss = advantages.pow(2).mean()
        entropy_loss = -0.01 * action_dist.entropy().mean()
        
        total_loss = actor_loss + critic_loss + entropy_loss
        
        # Update networks
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step() 