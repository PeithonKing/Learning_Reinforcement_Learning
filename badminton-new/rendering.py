from panda3dbase import *
from panda3d.core import Vec3, Vec4, LVector3

class MyApp(MyBaseApp):
    def __init__(self, court_half_length=6.7, court_half_width=3.05, player_height=1.7, player_reach=1.0):
        super().__init__()

        # Constants (for use in reset and update methods)
        self.court_half_length = court_half_length/2
        self.court_half_width = court_half_width/2
        self.player_height = player_height
        self.player_reach = player_reach

        self.init_camera(Vec3(1, -20, 10), Vec3(0, 0, 4))

        # Initialize lighting once
        self.init_lighting()

        # Create Court Floor (Dark Green)
        self.create_plane(width_x=15, width_y=8, center=Vec3(0, 0, -0.01), color=Vec4(0.1, 0.4, 0.1, 1))

        # Net
        self.vis_net = self.loader.loadModel("models/net.stl")
        self.vis_net.setPos(0, 0, 1.16)
        self.vis_net.setHpr(90, 0, 0)
        self.vis_net.reparentTo(self.render)

        # Court Lines
        self.vis_court = self.loader.loadModel("models/court.stl")
        self.vis_court.setPos(0, 0, 0.01)
        self.vis_court.setHpr(90, 0, 0)
        self.vis_court.reparentTo(self.render)

        # Create dynamic elements (shuttle and players)
        self.reset()
        
    def reset(self):
        # Remove old visual nodes if they exist (important for repeated calls)
        if hasattr(self, 'vis_shuttle') and self.vis_shuttle is not None:
            self.vis_shuttle.removeNode()
        for player_node in getattr(self, 'vis_players', []):
            if player_node is not None:
                player_node.removeNode()

        # Create Spheres (Initial placeholder positions)
        
        # Shuttle (Radius changed to 0.1)
        self.vis_shuttle = self.create_sphere(radius=0.1, center=Vec3(0, 0, 3), color=Vec4(1, 0, 1, 1)) # Magenta

        # Players (Using player_reach for sphere radius)
        # Team A (Player 1, 2) - Cyan
        self.vis_player1 = self.create_sphere(radius=self.player_reach, center=Vec3(-self.court_half_length, self.court_half_width, self.player_height), color=Vec4(0, 1, 1, 0.5))
        self.vis_player2 = self.create_sphere(radius=self.player_reach, center=Vec3(-self.court_half_length, -self.court_half_width, self.player_height), color=Vec4(0, 1, 1, 0.5))
        
        # Team B (Player 3, 4) - Yellow
        self.vis_player3 = self.create_sphere(radius=self.player_reach, center=Vec3(self.court_half_length, -self.court_half_width, self.player_height), color=Vec4(1, 1, 0, 0.5))
        self.vis_player4 = self.create_sphere(radius=self.player_reach, center=Vec3(self.court_half_length, self.court_half_width, self.player_height), color=Vec4(1, 1, 0, 0.5))

        # List of visual nodes for easy iteration in update_visuals
        self.vis_players = [self.vis_player1, self.vis_player2, self.vis_player3, self.vis_player4]
        
    def update_visuals(self, shuttle, players):
        self.vis_shuttle.setPos(LVector3(*shuttle.x))
        
        for i, player in enumerate(players):
            self.vis_players[i].setPos(LVector3(player.x[0], player.x[1], self.player_height))


if __name__ == "__main__":
	app = MyApp()
	app.run()