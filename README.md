# Learning Reinforcement Learning

This repository documents my journey in learning reinforcement learning, featuring implementations of algorithms like DQN and DDPG, as well as custom Gymnasium environments for experimentation.

## Progress

Here is a description (in chronological order) which folder (project) does what along with a short description. However a detailed description is provided in each folder.

- **[snake_ladder/](snake_ladder/)**: Using Q table. Very basic, numpy implementation. The game is, if the player is given a magical power of precisely controlling the outcome of the dice, what is the minimum number of steps the player can complete the game in.
- **[snake_ladder_revisit/](snake_ladder_revisit/)**: This project revisits the snake ladder problem. This time adding a custom Gymnasium environment for the snake ladder game. The main target was to design the reward in a better way for better learning. While sticking to the same tabular Q-learning algorithm, we changed the exploration strategy from epsilon-greedy to temperature-based softmax (boltzman) just for fun.
- **[mountain_car/](mountain_car/)**: Learned Deep Q learning. Used a basic neural network (using pytorch) to train the [mountain car environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/) from [gymnasium](https://gymnasium.farama.org/).
- **[gym_envs/](gym_envs/)**: Collection of custom Gymnasium environments. All custom gym envs we build go here, and we would use these to train RL.
- **[line_follower_v0/](line_follower_v0/)**: Using the custom env at [gym_envs/line_follower_v0](gym_envs/line_follower_v0). We train another DQN model. This is the second DQN model we trained.
- **[line_follower_v1/](line_follower_v1/)**: Using the custom env at [gym_envs/line_follower_v1](gym_envs/line_follower_v1). But this time, the actoion space was cotinuous, so we needed to learn actor-critic algorithm for this and using that instead of DQN.
- **[line_follower_v2/](line_follower_v2/)**: Continuous wheel speeds again, this time asking what the car needs to get through a sharp corner. A short fading memory fixes it. After that I took sensors away, down to a single dot.

- **[supertuxkart_v0/](supertuxkart_v0/)**: Using the custom env at [gym_envs/supertuxkart_v0](gym_envs/supertuxkart_v0). A Soft Actor-Critic with continuous steering and discrete buttons that races SuperTuxKart's built-in AI. This one needs a GPU.
- **[supertuxkart_v1/](supertuxkart_v1/)**: My own SAC driver in SuperTuxKart against the strongest game AI, plus a small model that decides when to fire. Six tracks, with the numbers.

## Plans

- [x] snake ladder
- [x] mountain_car
- [x] line_follower_v0
- [x] line_follower_v1
- [x] line_follower_v2
- [ ] badminton
- [ ] flappy birds
- [ ] fleet battle
- [ ] minesweeper
- [x] supertuxkart (from state numbers)

## Installation

1. **Clone the repo (including all submodules)**:

   ```bash
   git clone --recurse-submodules https://github.com/PeithonKing/Learning_Reinforcement_Learning.git
   cd Learning_Reinforcement_Learning
   ```

   <details>
      <summary>Extra steps for developers</summary>
      If I want to commit to this repository directly and make changes to the submodules, I might need to set the remote URL of the submodules to use SSH instead of HTTPS. To do this, run the following commands:

      ```bash
      cd gym_envs
      git remote set-url --push origin git@github.com:PeithonKing/gym_envs.git
      cd ..
      ```
   </details>

2. **Create a virtual environment** (optional but highly recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install PyTorch**:
   - GPU is mostly not needed, and all code works fast enough on CPU. You can install PyTorch for CPU like this:

     ```bash
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     ```

   - however if you absolutely want to use GPU and have a cuda supported NVIDIA Card, follow the instructions at [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/).

4. **Install requirements**:

   ```bash
   pip install -r requirements.txt
   ```

5. **Install the custom environments**:

   ```bash
   cd gym_envs  # hope you had cloned with submodules properly as mentioned
   pip install -e .  # install the custom gym environments
   cd ..  # go back to the root directory 😅
   ```
