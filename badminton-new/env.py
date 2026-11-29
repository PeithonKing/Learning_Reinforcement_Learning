import time
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from objects import Shuttle, Player, get_all_observations


class BadmintonEnv(gym.Env):
    metadata = {"render_modes": ["human", None], "render_fps": 60}

    def __init__(
        self,
        render_mode=None,
        height=1.7,
        get_v=False,
        get_a=False,
        hit_theta_range=1.0,

        reach=1.0,    # for player hitting the shuttle
        friction=0.5,  # for player
        drag_coeff=0.95,  # for shuttle
        max_acceleration=5.0,  # for the players
        max_impulse=15.0,  # for the shuttle while getting hit
        get_sv=True,
        dt=0.02, max_steps=5000,
        gravity=-9.81,
        net_height=1.55,
        court_bounds=(6.7, 3.05),
    ):
        super().__init__()

        self.render_mode = render_mode
        self.height = height
        self.get_v = get_v
        self.get_a = get_a
        self.hit_theta_range = hit_theta_range

        self.reach = reach
        self.drag_coeff = drag_coeff
        self.max_acceleration = max_acceleration
        self.max_impulse = max_impulse
        self.get_sv = get_sv
        self.friction = friction
        self.dt = dt
        self.max_steps = max_steps
        self.gravity = gravity
        self.net_height = net_height
        self.court_bounds = court_bounds

        self.renderer = None

        # Physics Objects
        self.players = [
            Player("1", "A", friction=friction, court_bounds=court_bounds, height=height, reach=reach, max_acceleration=max_acceleration),
            Player("2", "A", friction=friction, court_bounds=court_bounds, height=height, reach=reach, max_acceleration=max_acceleration),
            Player("1", "B", friction=friction, court_bounds=court_bounds, height=height, reach=reach, max_acceleration=max_acceleration),
            Player("2", "B", friction=friction, court_bounds=court_bounds, height=height, reach=reach, max_acceleration=max_acceleration)
        ]
        
        self.shuttle = Shuttle(drag_coeff=drag_coeff, gravity=gravity, max_impulse=max_impulse, net_height=net_height)

        # Observation Space Config
        # Base: 4 players * 2 pos = 8
        obs_dim = 8
        if self.get_v: obs_dim += 8
        if self.get_a: obs_dim += 8
        obs_dim += 3
        if self.get_sv: obs_dim += 3

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(4, obs_dim), dtype=np.float32
        )

        self.action_space = gym.spaces.Box(
            low=np.array([[0,0,0,-1,-1,-1]] * 4, dtype=np.float32),
            high=np.array([[1,1,1, 1, 1, 1]] * 4, dtype=np.float32),
            shape=(4,6)
        )
        
        if self.render_mode == "human":
            from rendering import MyApp
            self.renderer = MyApp(
                court_half_length=court_bounds[0],
                court_half_width=court_bounds[1],
                player_height=height,
                player_reach=reach
            )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        for p in self.players:
            p.reset()

        self.shuttle.reset()
        self.current_step = 0

        obs = get_all_observations(
            self.players, 
            self.shuttle, 
            get_v=self.get_v, 
            get_a=self.get_a, 
            get_sv=self.get_sv
        )

        if self.render_mode == "human":
            self.render()

        return obs, {}

    def step(self, action):
        dt = self.dt
        self.current_step += 1
        
        # 1. Update Shuttle Physics
        hit_net, hit_ground, out_of_bounds, current_side, last_touch = self.shuttle.step(dt)
        
        # 2. Update Players & Simulate Hits
        hitting_players = [False] * 4
        
        for i, p in enumerate(self.players):
            act = action[i]
            mode_gate, r, theta, phi = act[0], act[1], act[2], act[3]
            move_action = act[4:6]

            # Move Player (Apply movement logic)
            p.step(move_action * (1 - mode_gate), dt)

            # Check if hit is valid (gate open and shuttle on player's side)
            is_on_side = (p.team == "A" and self.shuttle.x[0] < 0) or \
                         (p.team == "B" and self.shuttle.x[0] > 0)
            
            last_touch_not_my_team = (last_touch is None) or (last_touch != p.team)

            if mode_gate > 0.1 and is_on_side and last_touch_not_my_team:
                success = p.apply_impulse(self.shuttle, r, theta, phi, mode_gate)
                if success:
                    hitting_players[i] = True
                    break

        # 3. Calculate Reward & Termination (Imaginary Function)
        rewards, terminated = calculate_reward(
            shuttle_last_touch=last_touch,
            hitting_players=hitting_players,
            shuttle=self.shuttle,
            hit_net=hit_net,
            hit_ground=hit_ground,
            out_of_bounds=out_of_bounds,
            current_side=current_side,
            rally_length=self.current_step
        )

        truncated = self.current_step >= self.max_steps

        if self.render_mode == "human":
            self.render()

        obs = get_all_observations(
            self.players, 
            self.shuttle, 
            get_v=self.get_v, 
            get_a=self.get_a, 
            get_sv=self.get_sv
        )

        return obs, rewards, terminated, truncated, {}

    def render(self):
        self.renderer.update_visuals(self.shuttle, self.players)
        self.renderer.taskMgr.step()
        # time.sleep(0.1)

    def close(self):
        try:
            self.renderer.destroy()
        except Exception as e:
            print(e)



def calculate_reward(
    shuttle_last_touch,
    hitting_players,
    shuttle,
    hit_net,
    hit_ground,
    out_of_bounds,
    current_side,
    rally_length
):
    rewards = np.zeros(4, dtype=float)
    terminated = False

    # 1. Reward for hitting the shuttle
    for i, hit in enumerate(hitting_players):
        if hit:
            rewards[i] += 1.0
            break

    # 2. Reward for velocity (to the team that touched last)
    v_reward = abs(shuttle.v[0]) / 50.0
    if shuttle_last_touch == "A":
        rewards[0:2] += v_reward
    elif shuttle_last_touch == "B":
        rewards[2:4] += v_reward

    # 3. Check Termination
    if hit_net:
        terminated = True
        # No specific penalty requested for net

    elif hit_ground:
        terminated = True
        
        
        # same_side = shuttle_last_touch == current_side
        # if out_of_bounds or same_side:
        #     # Penalty for hitting out or on own side
        #     if shuttle_last_touch == "A":
        #         rewards[0:2] -= 8.0
        #     elif shuttle_last_touch == "B":
        #         rewards[2:4] -= 8.0

    return rewards, terminated