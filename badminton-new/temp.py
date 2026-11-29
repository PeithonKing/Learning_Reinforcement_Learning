import numpy as np
import matplotlib.pyplot as plt

# 1. Define the input ranges
# theta is now restricted to [0, 1]
theta = -np.linspace(0, 1, 50) 
# phi defaults to [-1, 1] (covers 180 degrees horizontally)
phi = np.linspace(-1, 0.5, 50)  

theta_grid, phi_grid = np.meshgrid(theta, phi)

# 2. Apply the impulse function logic
# theta in [0, 1] maps to [0, pi/2] radians
theta_rad = theta_grid * (np.pi / 2)
# phi in [-1, 1] maps to [-pi/2, pi/2] radians
phi_rad = phi_grid * (np.pi / 2)

# Calculate coordinates
z = np.cos(theta_rad)
horiz = np.sin(theta_rad)
x = np.cos(phi_rad) * horiz
y = np.sin(phi_rad) * horiz

# 3. Plotting
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot the reference Unit Sphere (Wireframe)
u = np.linspace(0, 2 * np.pi, 30)
v = np.linspace(0, np.pi, 30)
xs = np.outer(np.cos(u), np.sin(v))
ys = np.outer(np.sin(u), np.sin(v))
zs = np.outer(np.ones(np.size(u)), np.cos(v))
ax.plot_wireframe(xs, ys, zs, color='gray', alpha=0.15, label='Unit Sphere')

# Plot the 'Covered' Surface (The Impulse Range)
# This will appear as a wedge on the surface
surf = ax.plot_surface(x, y, z, color='cyan', alpha=0.8, edgecolor='blue')

ax.quiver(0, 0, 0, 1.2, 0, 0, 
          color='red', 
          length=1.0, 
          arrow_length_ratio=0.1,
          linewidth=2)

# Axis limits and labels
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_xlim([-1, 1])
ax.set_ylim([-1, 1])
ax.set_zlim([-1, 1])
ax.set_aspect('equal')
ax.set_title(r'Impulse Coverage ($\theta \in [0, 1], \phi \in [-1, 1]$)')

plt.show()