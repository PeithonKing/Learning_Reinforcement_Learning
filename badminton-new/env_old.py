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
        drag_coeff=0.9,  # for shuttle
        max_acceleration=5.0,  # for the players
        max_impulse=50.0,  # for the shuttle while getting hit
        get_sv=True,
        dt=0.01, max_steps=5000,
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
        
        rewards = np.zeros(4, dtype=float)
        terminated = False
        truncated = False

        hit_count = 0
        
        # 1. Update Shuttle & Check Rally Outcomes
        hit_net, hit_ground, out_of_bounds, current_side, last_touch = self.shuttle.step(dt)

        if hit_net:
            terminated = True
            # print("TERMINATED: Net was hit")
            if last_touch == "A":
                rewards[0:2] = -1.0
                rewards[2:4] = 1.0
            elif last_touch == "B":
                rewards[0:2] = 1.0
                rewards[2:4] = -1.0
        
        elif hit_ground:
            terminated = True
            # print("TERMINATED: Ground Touched")
            if out_of_bounds:
                # Team that hit it out loses
                if last_touch == "A":
                    rewards[0:2] = -1.0
                    rewards[2:4] = 1.0
                elif last_touch == "B":
                    rewards[0:2] = 1.0
                    rewards[2:4] = -1.0
            else:
                # Team on the landing side loses
                if current_side == "A":
                    rewards[0:2] = -1.0
                    rewards[2:4] = 1.0
                else:
                    rewards[0:2] = 1.0
                    rewards[2:4] = -1.0

        shuttle_x = self.shuttle.x[0]
        
        # print("A" if shuttle_x < 0 else "B", "side")

        # 2. Update Players & Apply Penalties
        # Only update players if the rally hasn't ended yet
        if not terminated:
            for i, p in enumerate(self.players):
                # Parse actions: [mode_gate, r, theta, phi, ax, ay]
                act = action[i]
                mode_gate, r, theta, phi = act[0], act[1], act[2], act[3]
                move_action = act[4:6]

                # Move Player (scaling handled inside Player.step)
                net_proximity, outside = p.step(move_action * (1 - mode_gate), dt)

                # Penalties (using decimal fractions)
                if outside:
                    rewards[i] -= 1/100
                if net_proximity:
                    rewards[i] -= 1/200

                # Attempt Hit
                # Conditions: Gate > 0.1 AND Shuttle is on player's side
                is_on_side = (p.team == "A" and shuttle_x < 0) or (p.team == "B" and shuttle_x > 0)

                if mode_gate > 0.001 and is_on_side:
                    # Check for consecutive hit foul (hitting it twice in a row)
                    is_consecutive_foul = (self.shuttle.last_touch == p.team)
                    
                    if not is_consecutive_foul:

                        success = p.apply_impulse(self.shuttle, r, theta, phi, mode_gate)

                        if success:
                            hit_count += 1
                            rewards[i] += 5
                            # print("HIT")

                            # if is_consecutive_foul:
                            #     terminated = True
                            #     print(f"TERMINATED: Consecutive hits by same team, {mode_gate = }, {r = }")
                            #     if p.team == "A":
                            #         rewards[0:2] = -1.0
                            #         rewards[2:4] = 1.0
                            #     else:
                            #         rewards[0:2] = 1.0
                            #         rewards[2:4] = -1.0
                # elif is_on_side:
                    # print(f"FAILED HIT: {mode_gate = } too small")
                            

        # 3. Check "Double Hit" Foul
        # Since is_on_side restricts hits to the shuttle's current side, 
        # > 1 hit implies two players from the same team hit it.
        # We only check this if not already terminated (to preserve consecutive foul reward if it happened)
        if not terminated and hit_count > 1:
            terminated = True
            # print("TERMINATED: Shuttle hit twice by two players in same time step.")
            if shuttle_x < 0: 
                # Shuttle on A side -> Team A fouled
                rewards[0:2] = -1.0
                rewards[2:4] = 1.0
            else:
                # Shuttle on B side -> Team B fouled
                rewards[0:2] = 1.0
                rewards[2:4] = -1.0

        if self.current_step >= self.max_steps:
            truncated = True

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

    def close(self):
        try:
            self.renderer.destroy()
        except Exception as e:
            print(e)