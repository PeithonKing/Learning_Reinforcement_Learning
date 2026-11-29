from panda3d.core import *
from direct.showbase.ShowBase import ShowBase
import math

class MyBaseApp(ShowBase):
    def __init__(self):
        super().__init__(self)

    def create_plane(self, width_x=100, width_y=100, center=Vec3(0, 0, 0), color=Vec4(1, 1, 1, 1), texture=None):
        cm = CardMaker('plane')
        cm.setFrame(-width_x/2, width_x/2, -width_y/2, width_y/2)
        plane = self.render.attachNewNode(cm.generate())
        plane.setPos(center)
        plane.lookAt(0, 0, -1)
        plane.setColor(color)
        if texture:
            tex = self.loader.loadTexture(texture)
            plane.setTexture(tex)
        return plane

    def create_sphere(self, radius=1, center=Vec3(0, 0, 0), color=Vec4(1, 1, 1, 1)):
        sphere = self.loader.loadModel("models/Sphere.egg")
        sphere.setScale(radius/3.3)
        sphere.setPos(center)
        sphere.setColor(color)
        sphere.reparentTo(self.render)
        return sphere

    def create_sphere_high(self, radius=1, center=Vec3(0, 0, 0), color=Vec4(1, 1, 1, 1)):
        sphere = self.loader.loadModel("models/Sphere_HighPoly.egg")
        sphere.setScale(radius/3.3)
        sphere.setPos(center)
        sphere.setColor(color)
        sphere.reparentTo(self.render)
        return sphere

    def create_cube(self, size=Vec3(1, 1, 1), center=Vec3(0, 0, 0), color=Vec4(1, 1, 1, 1)):
        cube = self.loader.loadModel("models/Cube.egg")
        cube.setScale(size.x/3.3, size.y/3.3, size.z/3.3)
        cube.setPos(center)
        cube.setColor(color)
        cube.reparentTo(self.render)
        return cube

    def init_lighting(self):
        # Add ambient lighting
        alight = AmbientLight('alight')
        alight.setColor(Vec4(0.3, 0.3, 0.3, 1))
        self.render.setLight(self.render.attachNewNode(alight))

        # Add directional lighting
        dlight = DirectionalLight('dlight')
        dlight.setColor(Vec4(0.8, 0.8, 0.8, 1))
        dlnp = self.render.attachNewNode(dlight)
        dlnp.setHpr(45, -45, 0)  # Set direction
        self.render.setLight(dlnp)

    def init_camera(self, pos, lookat, rotateSensitivity=180, panSensitivity=0.22, zoomFactor=0.15):
        # Disable default mouse controls
        self.disableMouse()

        # Camera control sensitivities
        self.rotateSensitivity = rotateSensitivity
        self.panSensitivity = panSensitivity
        self.zoomFactor = zoomFactor

        # Mouse state variables
        self.mouseX = 0
        self.mouseY = 0
        self.dragging = False
        self.panning = False

        # Set initial camera position and look-at
        self.setCamera(pos, lookat)

        # Bind custom controls
        self.accept('mouse1', self.startRotate)
        self.accept('mouse1-up', self.stopRotate)
        self.accept('mouse3', self.startPan)
        self.accept('mouse3-up', self.stopPan)
        self.accept('wheel_up', self.zoomIn)
        self.accept('wheel_down', self.zoomOut)

        # Add camera update task
        self.taskMgr.add(self.updateCamera, 'updateCamera')

    def setCamera(self, pos, lookat):
        self.camera.setPos(pos)
        self.camera.lookAt(lookat)
        # Update orbit variables to match
        self.orbitCenter = lookat
        direction = (pos - lookat).normalized()
        self.distance = (pos - lookat).length()
        self.cameraH = math.degrees(math.atan2(direction.x, direction.y))
        self.cameraP = math.degrees(math.asin(direction.z))

    def startRotate(self):
        if self.mouseWatcherNode.hasMouse():
            self.mouseX = self.mouseWatcherNode.getMouseX()
            self.mouseY = self.mouseWatcherNode.getMouseY()
            self.dragging = True

    def stopRotate(self):
        self.dragging = False

    def startPan(self):
        if self.mouseWatcherNode.hasMouse():
            self.mouseX = self.mouseWatcherNode.getMouseX()
            self.mouseY = self.mouseWatcherNode.getMouseY()
            self.panning = True

    def stopPan(self):
        self.panning = False

    def zoomIn(self):
        self.distance *= 1-self.zoomFactor
        self.updateCameraPos()

    def zoomOut(self):
        self.distance *= 1+self.zoomFactor
        self.updateCameraPos()

    def updateCamera(self, task):
        if self.dragging and self.mouseWatcherNode.hasMouse():
            newX = self.mouseWatcherNode.getMouseX()
            newY = self.mouseWatcherNode.getMouseY()
            dx = newX - self.mouseX
            dy = newY - self.mouseY
            self.cameraH += dx * self.rotateSensitivity
            self.cameraP -= dy * self.rotateSensitivity
            self.cameraP = max(min(self.cameraP, 89), -89)  # Limit pitch
            self.mouseX = newX
            self.mouseY = newY
            self.updateCameraPos()
        elif self.panning and self.mouseWatcherNode.hasMouse():
            newX = self.mouseWatcherNode.getMouseX()
            newY = self.mouseWatcherNode.getMouseY()
            dx = newX - self.mouseX
            dy = newY - self.mouseY
            # Pan the orbit center
            right = self.camera.getQuat().getRight()
            up = self.camera.getQuat().getUp()
            self.orbitCenter += -right * dx * self.distance * self.panSensitivity - up * dy * self.distance * self.panSensitivity
            self.mouseX = newX
            self.mouseY = newY
            self.updateCameraPos()
        return task.cont

    def updateCameraPos(self):
        radH = math.radians(self.cameraH)
        radP = math.radians(self.cameraP)
        x = self.orbitCenter.x + self.distance * math.sin(radH) * math.cos(radP)
        y = self.orbitCenter.y + self.distance * math.cos(radH) * math.cos(radP)
        z = self.orbitCenter.z + self.distance * math.sin(radP)
        # print(f"Camera Position: ({x:.2f}, {y:.2f}, {z:.2f}), LookAt: ({self.orbitCenter.x:.2f}, {self.orbitCenter.y:.2f}, {self.orbitCenter.z:.2f})")
        self.camera.setPos(x, y, z)
        self.camera.lookAt(self.orbitCenter)


if __name__ == "__main__":
    MyBaseApp().run()
