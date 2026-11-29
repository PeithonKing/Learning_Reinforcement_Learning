import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import random, os
from collections import deque
import matplotlib.pyplot as plt
from tqdm import tqdm

from models import Actor, Critic
from env import BadmintonEnv
import time

# --- Hyperparameters ---
EPISODES = 1000
GAMMA = 0.99
LR_ACTOR = 1e-4
LR_CRITIC = 5e-4
BATCH_SIZE = 256
MEMORY_SIZE = 100000
TAU = 0.005
NOISE_STDDEV = 0.1  # Constant sigma for exploration
PLOT_FREQ = 5
MODEL_PATH = "ddpg_badminton.pth"
SEED =  np.random.randint(0, 1001)
print(f"{SEED = }")

# --- Env Configuration ---
height = 1.7
get_v = False
get_a = False
hit_theta_range = 1.0
get_sv = True

# set the seed
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

continue_training = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Experience Replay ---
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    def __len__(self):
        return len(self.buffer)


# --- Setup ---
env = BadmintonEnv(
    render_mode="human",
    height=height,
    get_v=get_v,
    get_a=get_a,
    hit_theta_range=hit_theta_range,
    get_sv=get_sv
)

# Observation space is (4, obs_dim), we just need the dim of a single player
state_dim = env.observation_space.shape[1] 
action_dim = env.action_space.shape[1]

# Hidden dims for models
hidden_dim = 256
hidden_layers = 2

actor = Actor(state_dim, action_dim, hidden_dim, hidden_layers).to(device)
actor_target = Actor(state_dim, action_dim, hidden_dim, hidden_layers).to(device)
actor_optimizer = optim.Adam(actor.parameters(), lr=LR_ACTOR)

critic = Critic(state_dim, action_dim, hidden_dim, hidden_layers).to(device)
critic_target = Critic(state_dim, action_dim, hidden_dim, hidden_layers).to(device)
critic_optimizer = optim.Adam(critic.parameters(), lr=LR_CRITIC)

start_episode = 0
episode_rewards = []
episode_lengths = []

if continue_training and os.path.exists(MODEL_PATH):
    print("Continuing training from saved model.")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor_target.load_state_dict(checkpoint["actor_target_state_dict"])
    critic.load_state_dict(checkpoint["critic_state_dict"])
    critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
    actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
    critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
    start_episode = checkpoint["episode"] + 1
    episode_rewards = checkpoint["episode_rewards"]
    episode_lengths = checkpoint["episode_lengths"]
    
    
actor_target.load_state_dict(actor.state_dict())
critic_target.load_state_dict(critic.state_dict())

memory = ReplayBuffer(MEMORY_SIZE)

# --- Training Loop ---
progress_bar = tqdm(total=EPISODES, initial=start_episode, dynamic_ncols=True)

for episode in range(start_episode, EPISODES):
    time.sleep(0.3)
    state, _ = env.reset()
    # state shape: (4, state_dim)
    
    done = False
    truncated = False
    step_count = 0
    total_reward = 0.0

    while not done and not truncated:
        step_count += 1
        
        # Select Action for all 4 players
        with torch.no_grad():
            s_tensor = torch.FloatTensor(state).to(device)
            # Pass sigma to forward for noise injection
            action = actor(s_tensor, sigma=NOISE_STDDEV).cpu().numpy()
            
            # Clip is handled implicitly by activation in model, but safety check for buffer
            # Action space is roughly -1 to 1 for tanh parts, 0 to 1 for sigmoid parts. 
            # The model output respects this naturally.

        next_state, rewards, done, truncated, _ = env.step(action)

        # Push 4 separate transitions (Self-Play)
        for i in range(4):
            memory.push(state[i], action[i], rewards[i], next_state[i], done or truncated)

        state = next_state
        # Sum rewards for all players for this step
        total_reward += np.mean(rewards)

        # Update if enough samples
        if len(memory) > BATCH_SIZE:
            batch = memory.sample(BATCH_SIZE)
            b_states, b_actions, b_rewards, b_next_states, b_dones = zip(*batch)

            b_states = torch.FloatTensor(np.array(b_states)).to(device)
            b_actions = torch.FloatTensor(np.array(b_actions)).to(device)
            b_rewards = torch.FloatTensor(b_rewards).unsqueeze(1).to(device)
            b_next_states = torch.FloatTensor(np.array(b_next_states)).to(device)
            b_dones = torch.FloatTensor(b_dones).unsqueeze(1).to(device)

            # Critic Update
            with torch.no_grad():
                next_actions = actor_target(b_next_states) # No noise for target
                target_q = critic_target(b_next_states, next_actions)
                expected_q = b_rewards + (1 - b_dones) * GAMMA * target_q

            current_q = critic(b_states, b_actions)
            critic_loss = nn.MSELoss()(current_q, expected_q)
            
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            # Actor Update
            # Maximize Critic value
            actor_loss = -critic(b_states, actor(b_states)).mean()
            
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            # Soft Target Updates
            for param, target_param in zip(critic.parameters(), critic_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1.0 - TAU) * target_param.data)
            for param, target_param in zip(actor.parameters(), actor_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1.0 - TAU) * target_param.data)

    episode_lengths.append(step_count)
    episode_rewards.append(total_reward)
    progress_bar.update(1)

    # --- Plotting & Saving ---
    if (episode + 1) % PLOT_FREQ == 0:

        avg_reward = np.mean(episode_rewards[-PLOT_FREQ:])
        progress_bar.set_description(f"Avg Reward: {avg_reward:.2f}")

        # Plot Average Reward
        window = 10
        if len(episode_rewards) >= window:
            left_pad = window // 2
            right_pad = window - left_pad - 1
            padded = np.concatenate((
                np.full(left_pad, episode_rewards[0]),
                episode_rewards,
                np.full(right_pad, episode_rewards[-1])
            ))
            smoothed_reward = np.convolve(padded, np.ones(window)/window, mode='valid')
        else:
            smoothed_reward = episode_rewards

        plt.figure(figsize=(10, 5))
        plt.plot(episode_rewards, alpha=0.3, color='tab:blue', label='Raw Avg Reward')
        plt.plot(range(len(smoothed_reward)), smoothed_reward, ".-", label=f'Smoothed ({window})')
        plt.xlabel("Episode")
        plt.ylabel("Average Reward")
        plt.title("Training Progress - Average Reward")
        plt.legend()
        plt.grid()
        # plt.ylim(-0.5, 1.0)
        plt.savefig("training_plot.png")
        plt.close()

        # --- Plot Episode Lengths (commented out, not deleted) ---
        avg_len = np.mean(episode_lengths[-PLOT_FREQ:])
        progress_bar.set_description(f"Avg Len: {avg_len:.1f}")
        window = 10
        if len(episode_lengths) >= window:
            smoothed = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
        else:
            smoothed = episode_lengths
        plt.figure(figsize=(10, 5))
        plt.plot(episode_lengths, alpha=0.3, color='tab:blue', label='Raw Length')
        plt.plot(range(len(smoothed)), smoothed, ".-", label=f'Smoothed ({window})')
        plt.xlabel("Episode")
        plt.ylabel("Steps (Rally Length)")
        plt.title("Training Progress - Rally Sustainability")
        plt.legend()
        plt.grid()
        plt.savefig("training_plot_length.png")
        plt.close()

        # Save Checkpoint
        torch.save({
            "episode": episode,
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "actor_target_state_dict": actor_target.state_dict(),
            "critic_target_state_dict": critic_target.state_dict(),
            "actor_optimizer_state_dict": actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": critic_optimizer.state_dict(),
            "episode_lengths": episode_lengths,
            "episode_rewards": episode_rewards,
            # Save env params
            "height": height,
            "get_v": get_v,
            "get_a": get_a,
            "hit_theta_range": hit_theta_range,
            "get_sv": get_sv
        }, MODEL_PATH)

env.close()
progress_bar.close()