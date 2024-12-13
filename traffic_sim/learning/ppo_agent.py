"""
Proximal Policy Optimization (PPO) agent for traffic simulation.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque

class PPOMemory:
    """Memory buffer for PPO."""
    
    def __init__(self, batch_size: int = 32):
        """Initialize memory buffer.
        
        Args:
            batch_size: Size of training batches
        """
        self.states = []
        self.actions = []
        self.probs = []
        self.vals = []
        self.rewards = []
        self.dones = []
        self.batch_size = batch_size
    
    def store(self, state, action, prob, val, reward, done):
        """Store experience in memory."""
        self.states.append(state)
        self.actions.append(action)
        self.probs.append(prob)
        self.vals.append(val)
        self.rewards.append(reward)
        self.dones.append(done)
    
    def clear(self):
        """Clear memory after update."""
        self.states = []
        self.actions = []
        self.probs = []
        self.vals = []
        self.rewards = []
        self.dones = []
    
    def generate_batches(self) -> List[Tuple]:
        """Generate training batches."""
        n_states = len(self.states)
        batch_start = np.arange(0, n_states, self.batch_size)
        indices = np.arange(n_states, dtype=np.int64)
        np.random.shuffle(indices)
        batches = [indices[i:i+self.batch_size] for i in batch_start]
        
        return [(
            np.array(self.states)[batch],
            np.array(self.actions)[batch],
            np.array(self.probs)[batch],
            np.array(self.vals)[batch],
            np.array(self.rewards)[batch],
            np.array(self.dones)[batch]
        ) for batch in batches]

class PPONetwork(nn.Module):
    """Neural network for PPO agent."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        """Initialize network architecture.
        
        Args:
            state_dim: Input state dimension
            action_dim: Number of possible actions
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Policy head (actor)
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Value head (critic)
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through network.
        
        Args:
            state: Input state tensor
            
        Returns:
            Tuple of (action probabilities, state value)
        """
        features = self.features(state)
        action_probs = self.policy(features)
        value = self.value(features)
        return action_probs, value

class PPOAgent:
    """PPO agent for traffic routing optimization."""
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 0.0003,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 policy_clip: float = 0.2,
                 value_clip: float = 0.2,
                 entropy_coef: float = 0.01,
                 batch_size: int = 32,
                 n_epochs: int = 4):
        """Initialize PPO agent.
        
        Args:
            state_dim: State space dimension
            action_dim: Action space dimension
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            policy_clip: PPO clipping parameter
            value_clip: Value function clipping parameter
            entropy_coef: Entropy coefficient for exploration
            batch_size: Training batch size
            n_epochs: Number of training epochs per update
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = PPONetwork(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        
        self.memory = PPOMemory(batch_size)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.policy_clip = policy_clip
        self.value_clip = value_clip
        self.entropy_coef = entropy_coef
        self.n_epochs = n_epochs
        
        self.value_loss_coef = 0.5
        self.max_grad_norm = 0.5
        
    def select_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """Select action using current policy.
        
        Args:
            state: Current state
            
        Returns:
            Tuple of (selected action, action log probability, state value)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_probs, value = self.network(state_tensor)
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)
        
        return action.item(), log_prob.item(), value.item()
    
    def compute_gae(self, rewards: List[float], values: List[float], dones: List[bool]) -> np.ndarray:
        """Compute Generalized Advantage Estimation.
        
        Args:
            rewards: List of rewards
            values: List of state values
            dones: List of done flags
            
        Returns:
            Array of advantage estimates
        """
        advantages = []
        gae = 0
        
        for t in reversed(range(len(rewards)-1)):
            delta = (rewards[t] + self.gamma * values[t+1] * (1-dones[t]) - values[t])
            gae = delta + self.gamma * self.gae_lambda * (1-dones[t]) * gae
            advantages.insert(0, gae)
        
        return np.array(advantages)
    
    def update(self):
        """Update policy and value networks."""
        for _ in range(self.n_epochs):
            for batch in self.memory.generate_batches():
                states, actions, old_probs, vals, rewards, dones = batch
                states = torch.FloatTensor(states).to(self.device)
                actions = torch.LongTensor(actions).to(self.device)
                old_probs = torch.FloatTensor(old_probs).to(self.device)
                vals = torch.FloatTensor(vals).to(self.device)
                
                # Compute advantages and returns
                advantages = self.compute_gae(rewards, vals, dones)
                advantages = torch.FloatTensor(advantages).to(self.device)
                returns = advantages + vals
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                
                # Get current predictions
                action_probs, values = self.network(states)
                action_dist = torch.distributions.Categorical(action_probs)
                new_probs = action_dist.log_prob(actions)
                entropy = action_dist.entropy().mean()
                
                # Compute probability ratio
                prob_ratio = (new_probs - old_probs).exp()
                
                # Compute PPO policy loss
                weighted_probs = advantages * prob_ratio
                weighted_clipped_probs = advantages * torch.clamp(
                    prob_ratio,
                    1.0 - self.policy_clip,
                    1.0 + self.policy_clip
                )
                policy_loss = -torch.min(weighted_probs, weighted_clipped_probs).mean()
                
                # Compute value loss with clipping
                values_clipped = vals + torch.clamp(
                    values - vals,
                    -self.value_clip,
                    self.value_clip
                )
                value_loss1 = (returns - values).pow(2)
                value_loss2 = (returns - values_clipped).pow(2)
                value_loss = 0.5 * torch.max(value_loss1, value_loss2).mean()
                
                # Compute total loss
                total_loss = (
                    policy_loss
                    + self.value_loss_coef * value_loss
                    - self.entropy_coef * entropy
                )
                
                # Update networks
                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
        
        self.memory.clear() 