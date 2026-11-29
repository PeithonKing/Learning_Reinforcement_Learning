from panda3dbase import *

class MyApp(MyBaseApp):
    def __init__(self):
        super().__init__()

        self.init_camera(Vec3(1, -20, 10), Vec3(0, 0, 4))
        # self.init_camera(Vec3(1.26, -0.00, 2.02), Vec3(0.26, -0.02, 1.46))
        # self.init_camera(Vec3(-20, -20, 20), Vec3(0, 0, 0))

        # Create a large plane
        self.create_plane(width_x=15, width_y=8, center=Vec3(0, 0, -0.01), color=Vec4(0.1, 0.4, 0.1, 1))
        # self.create_plane(width_x=15, width_y=8, center=Vec3(0, 0, -0.01), color=Vec4(0.1, 0.1, 0.3, 1))
        # self.create_plane(width_x=13.41, width_y=6.1, center=Vec3(0, 0, 0), color=Vec4(0.9, 0.9, 0.9, 1), texture="measurement_guide.png")

        # Create spheres
        self.create_sphere(radius=0.2, center=Vec3(0, 0, 0), color=Vec4(0, 0, 1, 1))
        self.create_sphere(radius=1.0, center=Vec3(+6.7/2, +3.05/2, 1.7), color=Vec4(1, 1, 1, 1))
        self.create_sphere(radius=1.0, center=Vec3(+6.7/2, -3.05/2, 1.7), color=Vec4(1, 1, 1, 1))
        self.create_sphere(radius=1.0, center=Vec3(-6.7/2, +3.05/2, 1.7), color=Vec4(1, 1, 1, 1))
        self.create_sphere(radius=1.0, center=Vec3(-6.7/2, -3.05/2, 1.7), color=Vec4(1, 1, 1, 1))
        
        self.create_sphere(radius=0.2, center=Vec3(+6.7, +3.05, 0.1), color=Vec4(0, 0, 1, 1))
        self.create_sphere(radius=0.2, center=Vec3(+6.7, -3.05, 0.1), color=Vec4(0, 0, 1, 1))
        self.create_sphere(radius=0.2, center=Vec3(-6.7, +3.05, 0.1), color=Vec4(0, 0, 1, 1))
        self.create_sphere(radius=0.2, center=Vec3(-6.7, -3.05, 0.1), color=Vec4(0, 0, 1, 1))
        
        # self.create_sphere(radius=0.01, center=Vec3(0, 0, 1.55), color=Vec4(1, 0, 1, 1))

        # Load the net model
        self.net = self.loader.loadModel("models/net.stl")
        self.net.setPos(0, 0, 1.16)  # Center at (0, 0, 1.5)
        self.net.setHpr(90, 0, 0)  # Rotate to align along y-axis
        self.net.reparentTo(self.render)

        # Load the net model
        self.net = self.loader.loadModel("models/court.stl")
        self.net.setPos(0, 0, 0.01)  # Center at (0, 0, 1.5)
        self.net.setHpr(90, 0, 0)  # Rotate to align along y-axis
        self.net.reparentTo(self.render)

        # self.create_cube(size=Vec3(1, 1, 1), center=Vec3(0, 0, 0.5), color=Vec4(0, 1, 0, 1))
        # self.create_cube(size=Vec3(1, 1, 1), center=Vec3(0, 0, 1.5), color=Vec4(0, 1, 0, 1))
        # self.create_cube(size=Vec3(1, 1, 1), center=Vec3(0, 0, 2.5), color=Vec4(0, 1, 0, 1))
        # self.create_cube(size=Vec3(1, 1, 1), center=Vec3(0, 0, 3.5), color=Vec4(0, 1, 0, 1))

        # Add lighting
        self.init_lighting()



app = MyApp()
app.run()