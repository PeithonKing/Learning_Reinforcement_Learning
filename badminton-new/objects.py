import numpy as np
from math import pi

class Shuttle:
    def __init__(self, pos0=None, vel0=None, drag_coeff=0.9, gravity=-9.81, max_impulse=20.0, net_height=1.55, court_bounds=(6.7, 3.05)):
        # self.x0 = np.array(pos0 if pos0 is not None else [0.0, 0.0, 3.0], dtype=float)
        self.x0 = np.array(pos0 if pos0 is not None else [3.2, 1.5, 4.0], dtype=float)
        self.v0 = np.array(vel0 if vel0 is not None else [0, 0.0, 0.0], dtype=float)

        self.drag_coeff = float(drag_coeff)
        self.gravity = np.array([0.0, 0.0, float(gravity)], dtype=float)
        self.max_impulse = float(max_impulse)

        self.net_height = float(net_height)
        self.court_bounds = (float(court_bounds[0]), float(court_bounds[1]))

        self.last_touch = None

        self.reset()

    def reset(self):
        # print("Shuttle reset")
        self.x = self.x0.copy()
        self.v = self.v0.copy()
        self.last_touch = None
        
        # add some randomness to speed
        self.x += np.random.uniform([-1, -1, -0.49], [1, 1, 0.49], size=3)
        # self.v += np.random.uniform([-1, -1, -0.49], [1, 1, 0.49], size=3)

    def step(self, dt):
        x_prev = self.x.copy()

        a = self.gravity - self.drag_coeff * self.v
        self.v += a * dt
        self.x += self.v * dt

        hit_ground = self.is_on_floor()

        hit_net = self.x[2] > 5  # should be False
        if (x_prev[0] <= 0.0 <= self.x[0]) or (x_prev[0] >= 0.0 >= self.x[0]):
            dx = self.x[0] - x_prev[0]
            if dx != 0.0:
                dzdx = (self.x[2] - x_prev[2]) / dx
                z_at_net = x_prev[2] - dzdx * x_prev[0]
                if z_at_net <= self.net_height:
                    hit_net = True

        half_length, half_width = self.court_bounds
        out_of_bounds = (abs(self.x[0]) > half_length) or (abs(self.x[1]) > half_width)

        current_side = "A" if self.x[0] < 0.0 else "B"

        return hit_net, hit_ground, out_of_bounds, current_side, self.last_touch

    def is_on_floor(self):
        return self.x[2] <= 0.0

    def apply_impulse(self, v, team):
        self.v = v * self.max_impulse
        self.last_touch = team
        # print(f"IMPULSE: ({np.linalg.norm(self.v)}), {self.v = }")

class Player:
    def __init__(self, name, team, x0=None, v0=None, friction=0.5, court_bounds=(6.7, 3.05), height=1.7, reach=1.0, max_acceleration=5.0):
        self.name = name
        self.team = team
        self.court_bounds = court_bounds
        self.height = height
        self.reach = reach
        self.max_acceleration = max_acceleration
        self.x0 = np.array(x0 or self._default_pos0(), dtype=float)
        self.v0 = np.array(v0 or [0.0, 0.0], dtype=float)
        assert friction < 1, "Friction coefficient cannot be more than 1"
        self.friction = friction
        self.reset()

    def _default_pos0(self):
        name=self.name
        team=self.team
        x_half, y_half = self.court_bounds
        if team == "A":
            if name == "1": return [-x_half / 2, +y_half / 2]
            else: return [-x_half / 2, -y_half / 2]
        else:
            if name == "1": return [+x_half / 2, -y_half / 2]
            else: return [+x_half / 2, +y_half / 2]

    def reset(self):
        self.x = self.x0.copy()
        self.v = self.v0.copy()
        self.a = np.zeros(2, dtype=float)
        self._out_steps = 0

    def step(self, a, dt):
        sign = 1 if self.team == "A" else -1
        a *= sign * self.max_acceleration  # input a was in player frame, convert to world frame
        self.a = a.copy()  # keep a copy for when get_state(get_a=True) is called
        a -= self.friction * self.v

        # euler integration
        self.v += a * dt
        self.x += self.v * dt

        # check out of bounds
        x_half, y_half = self.court_bounds
        x, y = self.x * sign    # check in team frame

        outside = abs(y) > y_half or x > 0 or x < -x_half
        self._out_steps = self._out_steps + 1 if outside else 0

        if x >= 0:  # bounce from net... we should actually penalise this though
            self.x[0] = 0
            self.v[0] = -self.v[0]

        net_proximity = abs(self.x[0]) <= (self.reach / 2.0)

        return net_proximity, outside

    def out(self):
        return self._out_steps

    def get_state(self, get_v=False, get_a=False):
        parts = [self.x[0], self.x[1]]
        if get_v: parts += [self.v[0], self.v[1]]
        if get_a: parts += [self.a[0], self.a[1]]
        return np.array(parts, dtype=float)

    def can_reach(self, shuttle):
        target = np.array([self.x[0], self.x[1], self.height], dtype=float)
        d = np.linalg.norm(shuttle.x - target)
        return d <= self.reach
    
    
    def apply_impulse(self, shuttle, r, theta, phi, mode_gate):
        if not self.can_reach(shuttle):
            return False  # cannot hit
        th = -theta if self.team == "B" else theta

        # Convert player-supplied normalized angles to radians
        theta_rad = th * (pi / 2)
        phi_rad = phi * (pi / 2)

        # Convert spherical to cartesian coordinates
        # x = r * sin(theta) * cos(phi)
        # y = r * sin(theta) * sin(phi)
        # z = r * cos(theta)
        z = np.cos(theta_rad)
        horiz = np.sin(theta_rad)
        x = np.cos(phi_rad) * horiz
        y = np.sin(phi_rad) * horiz
        dir_vec = np.array([x, y, z], dtype=float)

        # add the patched impulse to the shuttle velocity
        strength = r *  mode_gate
        shuttle.apply_impulse(dir_vec * strength, self.team)
        return True  # successful hit

    def __repr__(self):
        return f"Player {self.name} of team {self.team}"


def get_all_observations(players, shuttle, get_v=False, get_a=False, get_sv=True):
    # 1. Batch Extraction: Get all states at once
    all_states = np.array([p.get_state(get_v=get_v, get_a=get_a) for p in players])

    # Parse the raw array into components
    cursor = 0
    pos = all_states[:, cursor:cursor+2]
    cursor += 2

    vel = None
    if get_v:
        vel = all_states[:, cursor:cursor+2]
        cursor += 2

    acc = None
    if get_a:
        acc = all_states[:, cursor:cursor+2]

    # 2. Vectorized Setup
    # Signs: Team A (idx 0,1) = 1.0, Team B (idx 2,3) = -1.0
    signs = np.array([1.0, 1.0, -1.0, -1.0]).reshape(-1, 1)

    # Index Maps for "Who is who" relative to the Ego
    # the array the `idx_foo` maps, for the 4 players, who plays the role of foo
    # the columns are the players and the rows are the roles
    # idx_ego     = [0, 1, 2, 3]  # not needed, already sequential
    idx_partner = [1, 0, 3, 2]
    idx_opp1    = [2, 2, 0, 0]
    idx_opp2    = [3, 3, 1, 1]

    # 3. Build Features (All 4 players calculated in parallel)
    obs_parts = []

    # --- A. SELF (Absolute Position, Rotated) ---
    obs_parts.append(pos * signs)
    if get_v: obs_parts.append(vel * signs)
    if get_a: obs_parts.append(acc * signs)

    # --- B. PARTNER (Relative to Ego, Rotated) ---
    # Pos: (Partner_Pos - Ego_Pos) * Sign  <-- CRUCIAL ROTATION ON RELATIVE VECTORS
    obs_parts.append((pos[idx_partner] - pos) * signs)
    if get_v: obs_parts.append(vel[idx_partner] * signs) # Rotated Velocity
    if get_a: obs_parts.append(acc[idx_partner] * signs)

    # --- C. OPPONENTS (Relative to Ego, Rotated) ---
    # Opponent 1
    obs_parts.append((pos[idx_opp1] - pos) * signs)
    if get_v: obs_parts.append(vel[idx_opp1] * signs)
    if get_a: obs_parts.append(acc[idx_opp1] * signs)

    # Opponent 2
    obs_parts.append((pos[idx_opp2] - pos) * signs)
    if get_v: obs_parts.append(vel[idx_opp2] * signs)
    if get_a: obs_parts.append(acc[idx_opp2] * signs)

    # --- D. SHUTTLE (Relative to Ego, Rotated) ---
    s_pos = np.array(shuttle.x)
    s_vel = np.array(shuttle.v)

    # Position: XY are relative and rotated. Z is absolute height.
    d_sx = (s_pos[0] - pos[:, 0]) * signs.flatten()
    d_sy = (s_pos[1] - pos[:, 1]) * signs.flatten()
    d_sz = np.full(4, s_pos[2])

    obs_parts.append(np.stack([d_sx, d_sy, d_sz], axis=1))

    # Velocity: XY rotated. Z preserved.
    if get_sv:
        d_svx = np.full(4, s_vel[0]) * signs.flatten()
        d_svy = np.full(4, s_vel[1]) * signs.flatten()
        d_svz = np.full(4, s_vel[2])
        obs_parts.append(np.stack([d_svx, d_svy, d_svz], axis=1))

    # 4. Final Assembly
    return np.hstack(obs_parts)
