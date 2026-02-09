import matplotlib.pyplot as plt
from collections import deque
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pygame
from pygame.surface import SurfaceType
import math
from functools import cache

# colours
WHITE = (255,255,255)
GREY = (100,100,100)
BLACK = (0,0,0)
BLUE = (0,100,255)
ORANGE = (254,83,23)
GREEN = (0,200,100)
YELLOW = (253,167,46)
RED = (255,0,0)

# this is where all the images stored 
images = {
  "player_car": pygame.image.load("Images/player_car.png"),
  "car_thats_deaded": pygame.image.load("Images/car_thats_deaded.png"),
  "AI_car": pygame.image.load("Images/AI_car.png"),
  "grass": pygame.image.load("Images/grass.png"),
  "game_logo": pygame.image.load("Images/DriverAI logo.png")
}

# global variables needed for use 
pygame.init()
SCREEN_WIDTH, SCREEN_HEIGHT = 1278, 720
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), 0)
pygame.display.set_caption("Game Menu")
font = pygame.font.Font(None, 40)
isPygameIncluded = True
buttonPressed = "menu"

class TrackAgent(nn.Module):
  def __init__(self, input_dim=6, hidden_dim=64, output_dim=4):
    super(TrackAgent, self).__init__()
    # Define the neural network layers: input -> hidden -> hidden -> output
    self.fc1 = nn.Linear(input_dim, hidden_dim)
    self.fc2 = nn.Linear(hidden_dim, hidden_dim)
    self.out = nn.Linear(hidden_dim, output_dim)

  def forward(self, x):
    # Pass the input through the network with ReLU activations between layers
    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    return self.out(x)  # Final output layer without activation (for Q-values)
  
class Car:
  def __init__(self, grid):
    # Car setup including size, position, speed, angle, and track alignment
    self.showInputs = False
    self.squareWidth = 50 * grid.cellWidth * grid.numColumns / SCREEN_WIDTH
    self.width = 0.4 * self.squareWidth
    self.height = self.width * 2.5
    self._x = 375.
    self._y = 500.
    self._speed = 0.
    self.acceleration = -0.007
    self.top_speed = 2.0
    self.lastMovedFrame = 0
    self.isReversing = False
    self.angleDegrees = float(0) if grid.startingPositions[2] else float(90)
    self.angleRadians = float(0) if grid.startingPositions[2] else float(3.14159 / 2)
    self.angleAcceleration = 0.8
    self.centre = self._x + 0.5 * self.squareWidth, self._y + 0.5 * self.squareWidth

    # Define corner and edge geometry of the car
    self.cornerDeltas = [(-self.width/2, -self.height/2),  # top-left
                         (-self.width/2, self.height/2),   # bottom-left
                         (self.width/2, self.height/2),    # bottom-right
                         (self.width/2, -self.height/2)]   # top-right
    self.originDelta = (0, -self.height/2 + 5)
    self.corners = [addtuples(self.centre, delta) for delta in self.cornerDeltas]
    self.lines = [(addtuples(self.corners[i], (5, 5)), addtuples(self.corners[(i+1) % 4], (5, 5))) for i in range(4)]

    # Grid and state setup
    self.grid = grid
    self.origin = addtuples(self.centre, (5, -self.height / 2 + 5))
    self.inputLines = ()
    self.isDeaded = False
    self.loadImage()

  def becomeDeaded(self):
    # Mark car as 'dead' and update its appearance
    if self.isDeaded:
      return
    self.isDeaded = True
    self.loadImage()

  def loadImage(self):
    # Load and scale the car image depending on 'dead' state
    image = images["car_thats_deaded"] if self.isDeaded else images["player_car"]
    self.image = scale_image(image, (self.squareWidth, self.squareWidth))

  def isInTrack(self):
    # Determines if the car is still on the track
    if not (all(self.isCornersInTrack()) and all(self.isLinesInTrack())):
      self.becomeDeaded()
    return not self.isDeaded

  def drawLines(self, screen):
    # Visual representation of car's bounding lines with colour feedback
    colourMatch = {False: RED, True: GREEN}
    linesInTracks = self.isLinesInTrack()
    colours = [colourMatch[line] for line in linesInTracks]
    surface = pygame.Surface((screen.get_width(), screen.get_height()), pygame.SRCALPHA)
    for i in range(4):
      pygame.draw.line(surface, colours[i], self.lines[i][0], self.lines[i][1], 2)
    screen.blit(surface, (0, 0))

  def updateLines(self):
    # Recalculate car's edge lines based on its current position
    dot_offset = (5, 5)
    corrected_coordinates = [addtuples(corner, dot_offset) for corner in self.corners]
    self.lines = [(corrected_coordinates[i], corrected_coordinates[(i+1) % 4]) for i in range(4)]

  def getDots(self, draw=False, screen=None):
    # Optional: draw coloured dots on car's corners and origin
    colours = [GREEN if valid else RED for valid in self.isCornersInTrack()]
    for i, colour in enumerate(colours):
      createDot(self.corners[i], draw=draw, screen=screen, color=colour)
    createDot(self.centre, draw=draw, screen=screen, color=BLUE)
    createDot(addtuples(self.origin, (-5, -5)), draw=draw, screen=screen, color=BLUE)
    return self.corners

  def getTracks(self) -> tuple:
    # Return the track tiles the car corners are currently over
    tracks = []
    for corner in self.corners:
      row, col = self.grid.getGridPosition(corner)
      piece = self.grid.grid[row][col]
      if isinstance(piece, Track) and piece not in tracks:
        tracks.append((piece, row, col))
    return tuple(tracks)

  def isCornersInTrack(self) -> tuple:
    # Check if each corner of the car is within a track tile
    result = [False] * 4
    for track, row, col in self.getTracks():
      x, y = self.grid.getCoordinates((row, col))
      trackRect = pygame.Rect(x, y, self.grid.cellWidth, self.grid.cellWidth)
      for i, corner in enumerate(self.corners):
        if not result[i]:
          result[i] = trackRect.collidepoint(corner)
    return tuple(result)

  def isLinesInTrack(self) -> tuple:
    # Check for collision between car edges and track boundaries
    return tuple(
      not any(do_lines_intersect(line[0], line[1], grid_line[0], grid_line[1])
              for grid_line in self.grid.lines)
      for line in self.lines
    )

  def updateCorners(self):
    # Update corner positions based on current car centre and angle
    self.centre = self._x + 0.45 * self.squareWidth, self._y + 0.46 * self.squareWidth
    rotated_deltas = [rotate(self.angleRadians, delta) for delta in self.cornerDeltas]
    self.corners = [addtuples(self.centre, delta) for delta in rotated_deltas]
    self.origin = addtuples(self.centre, rotate(self.angleRadians, self.originDelta))

  def changeAngle(self, direction: str):
    # Adjust car's angle based on turning direction and speed
    if self.angleDegrees + self.angleAcceleration < 0:
      self.angleDegrees += 360
    elif self.angleDegrees + self.angleAcceleration > 360:
      self.angleDegrees -= 360

    # Determine turning sharpness depending on speed
    def cubic(x): return (x**3) / 281250 - (x**2) / 1500 + 2 * x / 75 + 25 / 36
    def rootx(x): return math.sqrt(x / 25)
    pct_speed = self._speed / self.top_speed * 100
    turningCoefficient = rootx(abs(pct_speed)) if abs(pct_speed) < 25 else cubic(abs(pct_speed))

    if direction == "left":
      self.angleDegrees -= self.angleAcceleration * turningCoefficient
    elif direction == "right":
      self.angleDegrees += self.angleAcceleration * turningCoefficient

    self.angleRadians = math.radians(self.angleDegrees)

  def changeSpeed(self, changeToSpeed, frame):
    # Modify car's speed and handle reversing/stop conditions
    self._speed = max(min(self._speed + changeToSpeed, self.top_speed), -self.top_speed)
    self._speed = round(self._speed, 4)

    # Reverse logic
    if self._speed > 0:
      self.isReversing = False
    elif self._speed < 0 and changeToSpeed < 0:
      self.isReversing = True
    if frame - self.lastMovedFrame > 9 and changeToSpeed < 0:
      self.isReversing = True
    elif 0.0 < round(self._speed, 2) < 0.15 and changeToSpeed > 0 and not self.isReversing:
      self._speed = 0

  def draw_around_center(self, screen):
    # Draw the car rotated around its centre
    rotated_image = pygame.transform.rotate(self.image, -self.angleDegrees)
    new_rect = rotated_image.get_rect(center=self.image.get_rect(topleft=(self._x, self._y)).center)
    screen.blit(rotated_image, new_rect.topleft)

class PlayerCar(Car):
  def __init__(self, grid):
    super().__init__(grid)
    self.distances = []  # To store sensor distances or other relevant metrics
    self._x = grid.startingPositions[0][0]
    self._y = grid.startingPositions[0][1]

  def resetPosition(self, grid):
    # Reset car to starting position and state if it has "died"
    if self.isDeaded:
      self._x, self._y = grid.startingPositions[0]
      self._speed = 0.
      self.pastSpeeds = [0.] * 30
      self.angleDegrees = 0.
      self.angleRadians = 0.
      self.isDeaded = False
      self.loadImage()

  def movement(self, keys, frame: int):
    # Handles player input for movement and turning
    moved = False
    self.lastMovedFrame += frame if self._speed != 0 else 0

    # Acceleration and reverse
    if keys[pygame.K_w] or keys[pygame.K_UP]:
      self.changeSpeed(self.acceleration, frame)
      moved = True
    elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
      moved = True
      if -self._speed > 0:
        self.changeSpeed(-self.acceleration * 2, frame)
      else:
        self.isReversing = True
        self.changeSpeed(-self.acceleration * 0.5, frame)

    # Steering input
    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
      self.changeAngle("left")
    elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
      self.changeAngle("right")

    # Natural deceleration if no input is given
    if -self._speed != 0 and not moved:
      if self.isReversing:
        self.changeSpeed(self.acceleration / 2, frame)
      else:
        if -self._speed >= (self.top_speed * 2 / 3):  # High speed
          self.changeSpeed(-self.acceleration / 3.3, frame)
        elif -self._speed >= (self.top_speed / 3):   # Medium speed
          self.changeSpeed(-self.acceleration / 3, frame)
        else:                                        # Low speed
          self.changeSpeed(-self.acceleration / 2.8, frame)

    # Update car position based on angle and speed
    self._x += math.sin(2 * math.pi - self.angleRadians) * self._speed
    self._y += math.cos(2 * math.pi - self.angleRadians) * self._speed

    # Prevent car from moving off screen
    self._x = max(0, min(self._x, SCREEN_WIDTH - self.width))
    self._y = max(0, min(self._y, SCREEN_HEIGHT - self.height))

    # Update geometry and status
    self.updateCorners()
    self.updateLines()
    self.isInTrack()

class AICar(Car):
  def __init__(self, grid):
    super().__init__(grid)
    # Setup AI start position and model
    self.closest_points = [[], []]
    self.gridPos = grid.finishGridPosition
    self._x = grid.startingPositions[1][0]
    self._y = grid.startingPositions[1][1]
    self.agent = TrackAgent()
    self.fitness = 0

  def load(self, filename):
    # Load neural network weights from file
    self.agent.load_state_dict(torch.load(filename))

  def save(self, filename):
    # Save neural network weights to file
    torch.save(self.agent.state_dict(), filename)

  def copy_from(self, parent):
    # Clone neural network weights from another AI car
    self.agent.load_state_dict(parent.agent.state_dict())

  def mutate(self, mutation_rate=0.1):
    # Apply random mutations to neural network parameters
    with torch.no_grad():
      for param in self.agent.parameters():
        if random.random() < mutation_rate:
          param += torch.randn_like(param) * 0.05

  def isNewGridPos(self) -> tuple[bool, bool]:
    # Returns whether the car has moved to a new tile, and if it's reached the finish
    oldGridPos = self.gridPos
    self.gridPos = self.grid.getGridPosition(self.centre)
    return (self.gridPos != oldGridPos and not self.isReversing, self.gridPos == self.grid.finishGridPosition)

  def reward_function(self):
    # Calculate fitness based on current state
    reward = 0
    if self.isDeaded:
      reward -= 100
    if self._speed == 0:
      reward -= 2
    if self.isNewGridPos()[0]:
      reward += 50
    if self.isReversing:
      reward -= 10
    self.fitness += reward
    return reward

  def resetPosition(self, grid):
    # Reset the AI car to start for replay/training
    if self.isDeaded:
      self._x, self._y = grid.startingPositions[1]
      self._speed = 0.
      self.pastSpeeds = [0.] * 30
      self.angleDegrees = 0.
      self.angleRadians = 0.
      self.isDeaded = False
      self.loadImage()

  def getOutputs(self, inputs: list):
    # Run inputs through the neural network and return chosen action index
    state_tensor = torch.tensor(inputs, dtype=torch.float32)
    with torch.no_grad():
      action_values = self.agent(state_tensor)
    action = int(torch.argmax(action_values).item())
    return action

  def getInputs(self) -> list[float]:
    # Return normalised distances to walls at 5 angles as input to the model
    if self.isDeaded:
      raise Exception("Outside of track. Make sure movement is not called when car is deaded.")

    distances = []
    startPos = self.origin
    maxLength = SCREEN_WIDTH * 1.2
    angle = (self.angleRadians - 3.14159/2) % (2 * 3.14159)
    angles = ((angle - 3.14159/2) % (2 * 3.14159),
              (angle - 3.14159/4) % (2 * 3.14159),
              angle,
              (angle + 3.14159/4) % (2 * 3.14195),
              (angle + 3.14159/2) % (2 * 3.14159))

    lines = []
    for ang in angles:
      end_x = startPos[0] + maxLength * math.cos(ang)
      end_y = startPos[1] + maxLength * math.sin(ang)
      lines.append((startPos, (end_x, end_y)))

    gridLines = self.grid.boundaryLines + self.grid.lines
    self.closest_points[0], distances = closest_intersections(lines, gridLines, distances)

    # Heuristically fill in any missing distances
    isHeuristic = [False] * 5
    for i, dist in enumerate(distances):
      if dist == float("inf"):
        prevDist = distances[i - 1] if i > 0 else None
        nextDist = distances[i + 1] if i < 4 else None
        neighbours = [d for d in (prevDist, nextDist) if isinstance(d, float) and d != float("inf")]
        if neighbours:
          distances[i] = math.prod(neighbours)**(1 / len(neighbours))  # geometric mean
        else:
          validDistances = [d for d in distances if d != float("inf")]
          distances[i] = sum(validDistances) / len(validDistances) if validDistances else 0
        isHeuristic[i] = True
        self.closest_points[0][i] = (startPos[0] + distances[i] * math.cos(angles[i]),
                                     startPos[1] + distances[i] * math.sin(angles[i]))
    self.closest_points[1] = isHeuristic

    # Normalise distances
    return [d / maxLength for d in distances]

  def drawInputs(self, screen):
    # Draw the lines used as neural network inputs (white or black depending on estimate)
    self.inputLines = [(self.origin, point) for point in self.closest_points[0]]
    self.inputLines = tuple(self.inputLines)
    if draw:
      for i in range(len(self.inputLines)):
        colour = BLACK if self.closest_points[1][i] else WHITE
        pygame.draw.line(screen, colour, self.inputLines[i][0], self.inputLines[i][1], width=2)

  def loadImage(self):
    # Load correct image for AI car
    image = images["car_thats_deaded"] if self.isDeaded else images["AI_car"]
    self.image = scale_image(image, (self.squareWidth, self.squareWidth))

  def movement(self, frame):
    # Determine and execute the AI's action based on its neural net output
    moved = False
    self.lastMovedFrame += frame if self._speed != 0 else 0

    inputs = self.getInputs()
    inputs.append(self._speed)
    action = self.getOutputs(inputs)

    if action == 0:
      self.changeAngle("left")
      self.action = "left"
    elif action == 1:
      self.changeAngle("right")
      self.action = "right"
    elif action == 2:
      self.changeSpeed(self.acceleration, frame)
      self.action = "Forward"
      moved = True
    elif action == 3:
      self.action = "Reverse"
      moved = True
      if -self._speed > 0:
        self.changeSpeed(-self.acceleration * 2, frame)
      else:
        self.isReversing = True
        self.changeSpeed(-self.acceleration * 0.5, frame)

    # Apply natural deceleration if not accelerating
    if -self._speed != 0 and not moved:
      if self.isReversing:
        self.changeSpeed(self.acceleration / 2, frame)
      else:
        if -self._speed >= (self.top_speed * 2 / 3):
          self.changeSpeed(-self.acceleration / 3.3, frame)
        elif -self._speed >= (self.top_speed / 3):
          self.changeSpeed(-self.acceleration / 3, frame)
        elif -self._speed < (self.top_speed / 3):
          self.changeSpeed(-self.acceleration / 2.8, frame)

    # Update position and geometry
    self._x += math.sin(2 * math.pi - self.angleRadians) * self._speed
    self._y += math.cos(2 * math.pi - self.angleRadians) * self._speed
    self._x = max(0, min(self._x, SCREEN_WIDTH - self.width))
    self._y = max(0, min(self._y, SCREEN_HEIGHT - self.height))

    self.updateCorners()
    self.updateLines()
    self.isInTrack()
    self.reward_function()

  def becomeDeaded(self):
    # Handle AI crash
    if self.isDeaded:
      return
    self.isDeaded = True
    if isPygameIncluded:
      self.loadImage()

class Track:
  def __init__(self, type, isVertical, image) -> None:
    # Define the track type, orientation, image, and internal direction mapping
    self.type = type
    self.isVertical = isVertical
    self.leadsTo = []
    self.image = image
    self.flip = { 
      "LEFT": "RIGHT",
      "RIGHT": "LEFT",
      "UP": "DOWN",
      "DOWN": "UP",
      "Default": "Default"
    }

  def isOutOfRange(self, gridPositions: tuple, direction: str) -> bool:
    # Check if the given direction leads out of the grid bounds
    directions = {
      "UP": (-1, 0),
      "DOWN": (1, 0),
      "LEFT": (0, -1),
      "RIGHT": (0, 1)
    }
    return min(addGridPositions(gridPositions, directions[direction])) < 0

  def getLeadsTo(self, cameFrom="Default") -> str:
    # Determine which direction this track leads to, excluding the entry direction
    cameFrom = self.flip[cameFrom]
    self.leadsTo.clear()

    if "straight" in self.type:
      self.leadsTo = ["UP", "DOWN"] if self.isVertical or "Vertical" in self.type else ["LEFT", "RIGHT"]
    elif "bendy" in self.type:
      if "L&" in self.type:
        self.leadsTo.append("LEFT")
      else:
        self.leadsTo.append("RIGHT")
      if "&U" in self.type:
        self.leadsTo.append("UP")
      else:
        self.leadsTo.append("DOWN")
    if cameFrom in self.leadsTo:
      self.leadsTo.remove(cameFrom)

    if "finish" in self.type:
      self.leadsTo = ["UP"] if self.isVertical or "Vertical" in self.type else ["DOWN"]

    return self.leadsTo[0]

  def createLines(self, coordinates: tuple, trackWidth) -> tuple[SurfaceType, list, SurfaceType, list]:
    # Draw lines representing the car boundaries and internal track lines
    surface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    boundarySurface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)

    start_pos, end_pos = coordinates, coordinates
    bStart_pos, bEnd_pos = coordinates, coordinates

    # Reference vectors for drawing bendy line diagonals
    vectors = [(370 * trackWidth / 500 - 10, 0), (0, 370 * trackWidth / 500 - 10)]

    lines = []
    boundaryLines = []

    if "Vert" in self.type:
      for i in range(2):
        start_pos = addtuples(coordinates, (trackWidth * i, 0))
        end_pos = addtuples(coordinates, (trackWidth * i, trackWidth))
        lines.append((start_pos, end_pos))
        pygame.draw.line(surface, BLUE, start_pos, end_pos, 2)

    elif "Hori" in self.type:
      for i in range(2):
        start_pos = addtuples(coordinates, (0, trackWidth * i))
        end_pos = addtuples(coordinates, (trackWidth, trackWidth * i))
        lines.append((start_pos, end_pos))
        pygame.draw.line(surface, BLUE, start_pos, end_pos, 2)

    elif "R&D" in self.type:
      start_pos, end_pos = list(map(addtuples, vectors, (start_pos, end_pos)))
      lines.append((start_pos, end_pos))
      pygame.draw.line(surface, BLUE, start_pos, end_pos, 2)

      # Add boundary lines from corners
      for i in range(2):
        bEnd_pos = addtuples(coordinates, (trackWidth, 0)) if i == 0 else addtuples(coordinates, (0, trackWidth))
        boundaryLines.append((coordinates, bEnd_pos))
        pygame.draw.line(boundarySurface, RED, coordinates, bEnd_pos, 2)

    elif "R&U" in self.type:
      start_pos = addtuples(coordinates, (0, trackWidth - vectors[0][0]))
      end_pos = addtuples(coordinates, (vectors[0][0], trackWidth))
      lines.append((start_pos, end_pos))
      pygame.draw.line(surface, BLUE, start_pos, end_pos, 2)

      for i in range(2):
        bStart_pos = addtuples(coordinates, (0, trackWidth))
        bEnd_pos = coordinates if i == 0 else addtuples(coordinates, (trackWidth, trackWidth))
        boundaryLines.append((bStart_pos, bEnd_pos))
        pygame.draw.line(boundarySurface, RED, bStart_pos, bEnd_pos, 2)

    elif "L&U" in self.type:
      start_pos = addtuples(coordinates, (trackWidth, trackWidth - vectors[0][0]))
      end_pos = addtuples(coordinates, (trackWidth - vectors[0][0], trackWidth))
      lines.append((start_pos, end_pos))
      pygame.draw.line(surface, BLUE, start_pos, end_pos, 2)

      for i in range(2):
        bStart_pos = addtuples(coordinates, (trackWidth, trackWidth))
        bEnd_pos = addtuples(coordinates, (0, trackWidth)) if i == 0 else addtuples(coordinates, (trackWidth, 0))
        boundaryLines.append((bStart_pos, bEnd_pos))
        pygame.draw.line(boundarySurface, RED, bStart_pos, bEnd_pos, 2)

    elif "L&D" in self.type:
      start_pos = addtuples(coordinates, (trackWidth - vectors[0][0], 0))
      end_pos = addtuples(coordinates, (trackWidth, vectors[0][0]))
      lines.append((start_pos, end_pos))
      pygame.draw.line(surface, BLUE, start_pos, end_pos, 2)

      for i in range(2):
        bStart_pos = addtuples(coordinates, (trackWidth, 0))
        bEnd_pos = coordinates if i == 0 else addtuples(coordinates, (trackWidth, trackWidth))
        boundaryLines.append((bStart_pos, bEnd_pos))
        pygame.draw.line(boundarySurface, RED, bStart_pos, bEnd_pos, 2)

    else:
      print("a track was added that isnt any type checked")

    return surface, lines, boundarySurface, boundaryLines

class Grid:
  def __init__(self, totalWidth: int) -> None:
    # Initialise grid dimensions, track images, and state
    self.numColumns = 16
    self.numRows = 9
    self.cellWidth = totalWidth // self.numColumns
    self.grid = [["None" for _ in range(self.numRows)] for _ in range(self.numColumns)]
    self.hasFinishLine = False
    self.finishGridPosition = (None, None)
    self.numOfTracks = 0

    # Load all track types with pre-scaled images
    self.tracks = {
      "bendyL&D": Track("bendyL&D", False, scale_image(pygame.image.load("Images/bendy track L&D.png"), (self.cellWidth, self.cellWidth))),
      "bendyL&U": Track("bendyL&U", False, scale_image(pygame.image.load("Images/bendy track L&U.png"), (self.cellWidth, self.cellWidth))),
      "bendyR&D": Track("bendyR&D", False, scale_image(pygame.image.load("Images/bendy track R&D.png"), (self.cellWidth, self.cellWidth))),
      "bendyR&U": Track("bendyR&U", False, scale_image(pygame.image.load("Images/bendy track R&U.png"), (self.cellWidth, self.cellWidth))),
      "finishHorizontal": Track("finishHorizontal", False, scale_image(pygame.image.load("Images/finish line horizontal.png"), (self.cellWidth, self.cellWidth))),
      "finishVertical": Track("finishVertical", True, scale_image(pygame.image.load("Images/finish line vertical.png"), (self.cellWidth, self.cellWidth))),
      "straightHorizontal": Track("straightHorizontal", False, scale_image(pygame.image.load("Images/straight track horizontal.png"), (self.cellWidth, self.cellWidth))),
      "straightVertical": Track("straightVertical", True, scale_image(pygame.image.load("Images/straight track vertical.png"), (self.cellWidth, self.cellWidth)))
    }

    # Track rotation relationships
    self.rotationMap = {
      "straightVertical": "straightHorizontal",
      "straightHorizontal": "straightVertical",
      "finishVertical": "finishHorizontal",
      "finishHorizontal": "finishVertical",
      "bendyR&D": "bendyL&D",
      "bendyL&D": "bendyL&U",
      "bendyL&U": "bendyR&U",
      "bendyR&U": "bendyR&D"
    }

    # Surfaces for debugging line overlays
    self.linesSurface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    self.lines = []
    self.boundaryLinesSurface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
    self.boundaryLines = []

    self.startingPositions = [tuple(), tuple(), bool()]
    self.showHitboxes = False

  def rotateTrack(self, trackName):
    # Rotate a track to the next orientation
    time.sleep(0.2)
    return self.rotationMap.get(trackName, trackName)

  def saveGrid(self):
    # Save the current grid configuration to a text file
    output = []
    transposed_grid = [[self.grid[col][row] for col in range(len(self.grid))] for row in range(len(self.grid[0]))]
    for j, row in enumerate(transposed_grid):
      line = ""
      for i, cell in enumerate(row):
        line += cell.type if isinstance(cell, Track) else cell
        line += " " if i + 1 != len(row) else "\n" if j + 1 != len(transposed_grid) else ""
      output.append(line)
    with open("grid.txt", "w") as file:
      file.writelines(output)

  def loadGrid(self):
    # Load grid from text file
    self.grid = [["None" for _ in range(self.numRows)] for _ in range(self.numColumns)]
    self.hasFinishLine = False
    self.finishGridPosition = (None, None)
    self.numOfTracks = 0

    with open("grid.txt", "r") as file:
      savedGrid = [line.split() for line in file.readlines()]

    if len(savedGrid) != self.numRows or len(savedGrid[0]) != self.numColumns:
      raise Exception("Invalid grid size")

    for rowIndex, row in enumerate(savedGrid):
      for columnIndex, cell in enumerate(row):
        self.addTrack(cell, (columnIndex, rowIndex), isGridPosition=True)

    self.isValidTrack()

  def draw(self, screen):
    # Draw the grid and optional debug lines
    for rowIndex, row in enumerate(self.grid):
      for columnIndex, track in enumerate(row):
        if isinstance(track, Track):
          screen.blit(track.image, self.getCoordinates((rowIndex, columnIndex)))
    if self.showHitboxes:
      screen.blit(self.linesSurface, (0, 0))
      screen.blit(self.boundaryLinesSurface, (0, 0))

  def isValidTrack(self) -> tuple[bool, str]:
    # Validate if a complete connected path exists from finish
    if not self.hasFinishLine:
      return False, "There is no finish line"
    path, pastDirections = [self.finishGridPosition], []
    directions = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
    numOfTracks = 0
    while True:
      if len(path) > (self.numColumns * self.numRows) + 1:
        return False, "The path is too long"
      row, col = path[-1]
      track = self.grid[row][col]
      if track == "None":
        return False, "The track is not connected"
      numOfTracks += 1
      if len(path) > 1 and "finish" in track.type:
        return numOfTracks - 1 == self.numOfTracks, "You have a disconnected track."
      direction = track.getLeadsTo(pastDirections[-1]) if pastDirections else track.getLeadsTo()
      pastDirections.append(direction)
      if track.isOutOfRange(path[-1], direction):
        return False, "The track goes out of the grid. Please reset."
      path.append(addGridPositions(path[-1], directions[direction]))

  def addTrack(self, trackName: str, coordinates: tuple[int, int], isGridPosition=False) -> bool:
    # Add a track to the grid and update drawing overlays
    if trackName in ("None", "delete"):
      return False
    track = self.tracks.get(trackName)
    if "finish" in track.type and self.hasFinishLine:
      return False
    rowIndex, columnIndex = coordinates if isGridPosition else self.getGridPosition(coordinates)
    if self.grid[rowIndex][columnIndex] != "None":
      return False

    self.grid[rowIndex][columnIndex] = track
    self.numOfTracks += 1

    surface, lines, boundarySurface, boundaryLines = track.createLines(self.getCoordinates((rowIndex, columnIndex)), self.cellWidth)
    self.linesSurface.blit(surface, (0, 0))
    self.lines.extend(lines)

    if "bendy" in track.type:
      self.boundaryLinesSurface.blit(boundarySurface, (0, 0))
      self.boundaryLines.extend(boundaryLines)

    if "finish" in track.type:
      self.hasFinishLine = True
      self.finishGridPosition = (rowIndex, columnIndex)
      if track.isVertical:
        self.startingPositions = [
          addtuples(self.getCoordinates((rowIndex, columnIndex)), (0, self.cellWidth * 240 / 590)),
          addtuples(self.getCoordinates((rowIndex, columnIndex)), (self.cellWidth * 110 / 350, self.cellWidth * 300 / 590)),
          True
        ]
      else:
        self.startingPositions = [
          addtuples(self.getCoordinates((rowIndex, columnIndex)), (self.cellWidth * -20 / 820, self.cellWidth * -15 / 485)),
          addtuples(self.getCoordinates((rowIndex, columnIndex)), (self.cellWidth * -70 / 820, self.cellWidth * 190 / 485)),
          False
        ]
    return True

  def removeTrack(self, coordinates) -> bool:
    # Remove a track from the grid
    try:
      rowIndex, columnIndex = self.getGridPosition(coordinates)
    except Exception:
      return False
    if self.grid[rowIndex][columnIndex] == "None":
      return True
    if "finish" in self.grid[rowIndex][columnIndex].type:
      self.hasFinishLine, self.finishGridPosition, self.isFinishLineVertical = False, (None, None), None
    self.grid[rowIndex][columnIndex] = "None"
    self.numOfTracks -= 1
    return True

  def getGridPosition(self, coordinates) -> tuple:
    # Convert screen coordinates to grid position
    if coordinates[0] > self.cellWidth * self.numColumns or coordinates[1] > self.cellWidth * self.numRows:
      raise Exception("The coordinates are not on the screen.")
    return int(coordinates[0] // self.cellWidth), int(coordinates[1] // self.cellWidth)

  def getCoordinates(self, gridPosition: tuple[int, int]) -> tuple:
    # Convert grid position to top-left screen coordinates
    x = gridPosition[0] * self.cellWidth
    y = gridPosition[1] * self.cellWidth
    if max(x, y) > self.cellWidth * max(self.numRows, self.numColumns):
      raise Exception("x or y coordinate is out of range of screen")
    return x, y

@cache
def line_intersection(p1, p2, p3, p4) -> tuple | None:
  # Calculate the intersection point between line segments (p1, p2) and (p3, p4)
  x1, y1 = p1
  x2, y2 = p2
  x3, y3 = p3
  x4, y4 = p4

  denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
  if denom == 0:
    return None  # Lines are parallel

  # Intersection point (px, py)
  px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
  py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom

  # Ensure point lies within both segments
  if (min(x1, x2) <= px <= max(x1, x2) and
      min(y1, y2) <= py <= max(y1, y2) and
      min(x3, x4) <= px <= max(x3, x4) and
      min(y3, y4) <= py <= max(y3, y4)):
      return (px, py)
  return None

@cache
def do_lines_intersect(p1, p2, p3, p4):
  # Check if two line segments intersect using cross product
  def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

  return (cross(p1, p3, p4) * cross(p2, p3, p4) < 0) and (cross(p3, p1, p2) * cross(p4, p1, p2) < 0)

@cache
def rotate(theta, delta: tuple):
  # Rotate a vector `delta` by `theta` radians
  newDeltaX = delta[0] * math.cos(theta) - delta[1] * math.sin(theta)
  newDeltaY = delta[0] * math.sin(theta) + delta[1] * math.cos(theta)
  return newDeltaX, newDeltaY

@cache
def addtuples(tupleOne, tupleTwo) -> tuple:
  # Add two tuples element-wise
  result = tuple(map(lambda i, j: i + j, tupleOne, tupleTwo))
  return result

@cache
def addGridPositions(gridPos1: tuple, gridPos2: tuple, subtract=False) -> tuple:
  # Add or subtract two grid positions
  if subtract:
    rowIndex = gridPos1[0] - gridPos2[0]
    columnIndex = gridPos1[1] - gridPos2[1]
  else:
    rowIndex = gridPos1[0] + gridPos2[0]
    columnIndex = gridPos1[1] + gridPos2[1]
  return rowIndex, columnIndex

def closest_intersections(listA, listB, distances) -> tuple[list, ...]:
  """Finds the closest intersection point for each line in listA with any line in listB."""
  closest_points = []

  for lineA in listA:
    p1, p2 = lineA
    min_dist = float('inf')
    closest_point = None

    for lineB in listB:
      p3, p4 = lineB
      intersection = line_intersection(p1, p2, p3, p4)
      if intersection:
        # Use squared distance for performance (no sqrt)
        dist = (p1[0] - intersection[0]) ** 2 + (p1[1] - intersection[1]) ** 2
        if dist < min_dist:
          min_dist = dist
          closest_point = intersection

    closest_points.append(closest_point)
    distances.append(math.sqrt(min_dist))  # Actual distance

  return closest_points, distances

def make_graph(generations, fitness_scores):
    """Creates and returns a transparent fitness graph as a pygame image."""
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    ax.plot(generations, fitness_scores, label="Best Fitness", color="#FFAC32", linewidth=2)

    ax.set_xlabel("Generation", color="white")
    ax.set_ylabel("Fitness", color="white")
    ax.set_title("Fitness Progression", color="white")
    ax.tick_params(colors="white")

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.legend(facecolor="none", edgecolor="none", labelcolor="white")

    canvas = FigureCanvas(fig)
    canvas.draw()

    raw_data = canvas.renderer.tostring_argb()
    size = canvas.get_width_height()
    plt.close(fig)

    return pygame.image.fromstring(raw_data, size, "ARGB")

def draw_button(text, x, y, w, h, color, action=None):
    """Draws a button with hover effect and detects clicks."""
    global buttonPressed
    mouse = pygame.mouse.get_pos()
    click = pygame.mouse.get_pressed()

    # Hover effect (darken colour)
    if x < mouse[0] < x + w and y < mouse[1] < y + h:
        pygame.draw.rect(screen, (color[0]*0.8, color[1]*0.8, color[2]*0.8), (x, y, w, h))
        if click[0] and action:
            buttonPressed = action
            time.sleep(0.3)  # Debounce
    else:
        pygame.draw.rect(screen, color, (x, y, w, h))

    # Render text
    text_surf = font.render(text, True, WHITE)
    text_rect = text_surf.get_rect(center=(x + w // 2, y + h // 2))
    screen.blit(text_surf, text_rect)

def showPopup(screen, message: str):
    """Displays a centered popup window with a message and 'OK' button."""
    popup_width, popup_height = 400, 150
    popup_x = SCREEN_WIDTH // 2 - popup_width // 2
    popup_y = SCREEN_HEIGHT // 2 - popup_height // 2

    font = pygame.font.Font(None, 36)
    message_surface = font.render(message, True, BLACK)

    popup_running = True
    while popup_running:
        screen.fill(GREY, (popup_x, popup_y, popup_width, popup_height))
        pygame.draw.rect(screen, BLACK, (popup_x, popup_y, popup_width, popup_height), 3)
        screen.blit(message_surface, (popup_x + 50, popup_y + 40))

        draw_button("OK", popup_x + 150, popup_y + 80, 100, 40, RED, "ok_popup")

        pygame.display.update()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
            keys = pygame.key.get_pressed()
            if keys[pygame.K_ESCAPE] or buttonPressed == "ok_popup":
                popup_running = False

def menu_screen():
    """Displays the main menu with navigation buttons."""
    screen.fill(BLACK)
    screen.blit(images["game_logo"], (SCREEN_WIDTH // 2 - 250, 50))
    draw_button("Play Game", SCREEN_WIDTH // 2 - 140, 200, 200, 50, BLUE, "play game1")
    draw_button("Training Centre", SCREEN_WIDTH // 2 - 140, 300, 200, 50, YELLOW, "train ai1")
    draw_button("Track Editor", SCREEN_WIDTH // 2 - 140, 400, 200, 50, GREEN, "edit track")
    draw_button("Quit", SCREEN_WIDTH // 2 - 140, 500, 200, 50, RED, "quit")

def pickMode(screen):
    """Displays options to choose between Manual, AI or AI Showdown modes."""
    screen.fill(BLACK)
    screen.blit(images["game_logo"], (SCREEN_WIDTH // 2 - 250, 50))
    draw_button("Manual", SCREEN_WIDTH // 2 - 140, 200, 200, 50, BLUE, "play game2 manual")
    draw_button("Play with AI 1", SCREEN_WIDTH // 2 - 140, 300, 200, 50, YELLOW, "play game2 ai1")
    draw_button("Play with AI 2", SCREEN_WIDTH // 2 - 140, 400, 200, 50, GREEN, "play game2 ai2")
    draw_button("AI Showdown", SCREEN_WIDTH // 2 - 140, 500, 200, 50, ORANGE, "play game2 AIshowdown")
    draw_button("Back", SCREEN_WIDTH // 2 - 140, 600, 200, 50, RED, "menu")

def pickAI(screen):
    """Displays AI training options."""
    screen.fill(BLACK)
    screen.blit(images["game_logo"], (SCREEN_WIDTH // 2 - 250, 50))
    draw_button("New", SCREEN_WIDTH // 2 - 140, 200, 200, 50, BLUE, "train ai2 new")
    draw_button("Train AI 1", SCREEN_WIDTH // 2 - 140, 300, 200, 50, YELLOW, "train ai2 model1")
    draw_button("Train AI 2", SCREEN_WIDTH // 2 - 140, 400, 200, 50, GREEN, "train ai2 model2")
    draw_button("Back", SCREEN_WIDTH // 2 - 140, 500, 200, 50, RED, "menu")

def overrideAI(screen):
    """Displays menu to reset existing AI models."""
    screen.fill(BLACK)
    screen.blit(images["game_logo"], (SCREEN_WIDTH // 2 - 250, 50))
    draw_button("Reset AI 1", SCREEN_WIDTH // 2 - 140, 200, 200, 50, BLUE, "train ai2 override1")
    draw_button("Reset AI 2", SCREEN_WIDTH // 2 - 140, 300, 200, 50, YELLOW, "train ai2 override2")
    draw_button("Back", SCREEN_WIDTH // 2 - 140, 400, 200, 50, RED, "train ai1")

def editTrack(screen):
    """Interactive editor for building custom race tracks."""
    grid = Grid(1178)
    grid.loadGrid()

    # UI Layout
    screen.fill(BLACK)
    pygame.draw.rect(screen, GREY, (0, SCREEN_HEIGHT - 56, SCREEN_WIDTH, 56))
    pygame.draw.rect(screen, GREY, (SCREEN_WIDTH - 100, 0, 100, SCREEN_HEIGHT))
    screen.blit(pygame.transform.scale(images["game_logo"], (140, 50)), (10, SCREEN_HEIGHT - 55))

    font = pygame.font.Font(None, 30)
    texts = ["Current:", "Back: Esc", "Straight:", "S", "Corner: C", "Finish: F", "Rotate: R",
             "Delete: Right Click OR D", "Place: Left Click", "Nothing:", "Space", "Reset: Del"]
    positions = [(SCREEN_WIDTH - 90, 10), (200, SCREEN_HEIGHT - 40), (SCREEN_WIDTH - 90, 270), 
                 (SCREEN_WIDTH - 60, 295), (SCREEN_WIDTH - 95, 340), (SCREEN_WIDTH - 95, 380),
                 (350, SCREEN_HEIGHT - 40), (750, SCREEN_HEIGHT - 40), (500, SCREEN_HEIGHT - 40),
                 (SCREEN_WIDTH - 90, 420), (SCREEN_WIDTH - 80, 445), (1050, SCREEN_HEIGHT - 40)]
    
    surfaces_and_rects = [
        (font.render(text, True, WHITE), font.render(text, True, WHITE).get_rect(topleft=pos))
        for text, pos in zip(texts, positions)
    ]

    screen.blits(surfaces_and_rects)
    grid.draw(screen)
    draw_button("Save", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 130, 80, 50, GREEN, "save track")
    draw_button("Back", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 60, 80, 50, RED, "menu")
    pygame.display.update()

    action = False
    currentTrack = "None"
    editTrackRunning = True

    # Track Editor Loop
    while editTrackRunning:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                editTrackRunning = False

        editTrackKeys = pygame.key.get_pressed()
        editTrackMouse = pygame.mouse.get_pressed()
        editTrackMouse_pos = pygame.mouse.get_pos()

        # Keyboard commands
        if editTrackKeys[pygame.K_ESCAPE]:
            time.sleep(0.2)
            editTrackRunning = False
        elif editTrackKeys[pygame.K_r]:
            action = True
            currentTrack = grid.rotateTrack(currentTrack)
        elif editTrackKeys[pygame.K_s]:
            action = True
            currentTrack = "straightVertical"
        elif editTrackKeys[pygame.K_f]:
            action = True
            currentTrack = "finishVertical"
        elif editTrackKeys[pygame.K_c]:
            action = True
            currentTrack = "bendyR&U"
        elif editTrackKeys[pygame.K_d]:
            action = True
            currentTrack = "delete"
        elif editTrackKeys[pygame.K_SPACE]:
            action = True
            currentTrack = "None"
        elif editTrackKeys[pygame.K_DELETE]:
            action = True
            grid.loadGrid()

        # Mouse-based placement and removal
        if editTrackMouse[0] and currentTrack not in ("None", "delete"):
            action = True
            grid.addTrack(currentTrack, editTrackMouse_pos)
        elif (editTrackMouse[2] and currentTrack == "None") or (currentTrack == "delete" and editTrackMouse[0]):
            action = True
            grid.removeTrack(editTrackMouse_pos)
        if editTrackMouse_pos[0] > SCREEN_WIDTH - 90 and editTrackMouse_pos[1] > SCREEN_HEIGHT - 130:
            action = True

        # Redraw when action taken
        if action:
            action = False
            screen.fill(BLACK)
            pygame.draw.rect(screen, GREY, (0, SCREEN_HEIGHT - 56, SCREEN_WIDTH, 56))
            pygame.draw.rect(screen, GREY, (SCREEN_WIDTH - 100, 0, 100, SCREEN_HEIGHT))
            screen.blit(pygame.transform.scale(images["game_logo"], (130, 50)), (10, SCREEN_HEIGHT - 55))
            screen.blits(surfaces_and_rects)

            # Preview selected track
            if currentTrack not in ("None", "delete"):
                image = grid.tracks.get(currentTrack).image
                image_rect = image.get_rect(midtop=(SCREEN_WIDTH - 50, 50))
                screen.blit(image, image_rect)

            grid.draw(screen)
            draw_button("Save", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 130, 80, 50, GREEN, "save track")
            draw_button("Back", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 60, 80, 50, RED, "menu")
            pygame.display.update()

        # Button handling
        if buttonPressed == "menu":
            editTrackRunning = False
        elif buttonPressed == "save track":
            isValidTrack, errorMessage = grid.isValidTrack()
            if isValidTrack:
                grid.saveGrid()
                editTrackRunning = False
            else:
                showPopup(screen, errorMessage)
                action = True

def train(screen, saveModelPath: str, loadModelPath: str | None = None):
    """
    Evolves an AI model using a genetic algorithm with fitness-based selection.
    Trains and mutates AI cars over multiple generations, and visualises progress.
    """
    isPygameIncluded = False
    grid = Grid(SCREEN_WIDTH)
    grid.loadGrid()
    generations, fitness_scores, time_records = [], [], []

    numCars = 10
    cars = [AICar(grid) for _ in range(numCars)]
    running = True
    generation = 0

    # Load model if provided and set to training mode
    for car in cars:
        try:
            if loadModelPath:
                car.load(loadModelPath)
        except Exception:
            print("Model not found")
        car.agent.train()

    numOfFrames = 300
    while running:
        start_time = time.time()
        generation += 1

        # Reset fitness
        for car in cars:
            car.fitness = 0

        frames = []

        # Simulate each AI car
        for car in cars:
            frame = 0
            for _ in range(numOfFrames):
                frame += 1
                car.movement(frame=frame)
                if car.isDeaded:
                    break
            frames.append(frame)

        # Rank cars by fitness
        cars.sort(key=lambda car: car.fitness, reverse=True)
        generations.append(generation)
        fitness_scores.append(cars[0].fitness)

        # Evolution: selection, reproduction, mutation
        old_cars = cars
        top_cars = cars[:3]
        new_cars = []
        for _ in range(numCars):
            parent = random.choice(top_cars)
            child = AICar(grid)
            child.copy_from(parent)
            child.mutate()
            new_cars.append(child)
        cars = new_cars

        # Dynamic frame adjustment based on top fitness
        fitness = sum(x.fitness for x in top_cars) / 3
        ideal_frames = int(fitness + 100 * 2.5)
        if numOfFrames < ideal_frames and ideal_frames < 300:
            numOfFrames = ideal_frames

        # Track timing
        end_time = time.time()
        time_records.append(end_time - start_time)
        avg_time = sum(time_records) / len(time_records)

        # Display training stats and graph
        pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        screen.fill(BLACK)
        screen.blit(font.render(f"Generation: {generation}", True, WHITE), (20, 20))
        screen.blit(font.render(f"Avg Time/Gen: {avg_time:.2f}s", True, WHITE), (20, 50))
        screen.blit(font.render(f"Current Score: {top_cars[0].fitness}", True, WHITE), (20, 80))
        screen.blit(font.render("Press Space to watch generation " + str(generation), True, WHITE), (SCREEN_WIDTH//2 - 50, SCREEN_HEIGHT - 140))

        draw_button("Save", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 130, 80, 50, GREEN, "save model")
        draw_button("Back", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 60, 80, 50, RED, "back")

        graph = make_graph(generations, fitness_scores)
        screen.blit(graph, (300, 150))
        pygame.display.update()

        # Handle input
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    playGame(AI=True, generation=old_cars)

        # Button press logic
        if buttonPressed == "save model":
            cars[0].save(saveModelPath)
            running = False
            break
        elif buttonPressed == "back":
            running = False
            break

def createDot(center: tuple, draw=False, screen: SurfaceType | None = None, color=RED) -> SurfaceType:
    """
    Creates a circular dot Surface. Optionally draws it onto the screen.
    Used for visual debugging (e.g. track corners, car sensors).
    """
    circ = pygame.Surface((10, 10), pygame.SRCALPHA)
    pygame.draw.circle(circ, color=color, center=(5, 5), radius=5, width=100)
    if draw and isinstance(screen, SurfaceType):
        screen.blit(circ, center)
    return circ

def createText(text, x, y):
    """Renders a given string as a pygame surface with centre at (x, y)."""
    font = pygame.font.Font('freesansbold.ttf', 24)
    text = font.render(text, True, WHITE)
    textRect = text.get_rect()
    textRect.center = (x, y)
    return text, textRect

def draw(screen, images: list, cars, texts, grid):
    """Draws the background, grid, cars, and on-screen texts."""
    for image, position in images:
        screen.blit(image, position)

    grid.draw(screen)

    for i, text in enumerate(texts):
        textSurface, textRect = createText(text, SCREEN_WIDTH // 10, SCREEN_HEIGHT // 16 * (i + 1))
        screen.blit(textSurface, textRect)

    for car in cars:
        car.draw_around_center(screen)

def scale_image(image, factor: float | tuple) -> SurfaceType:
    """Scales an image by a given factor (float or tuple for direct size)."""
    if isinstance(factor, float):
        size = round(image.get_width() * factor), round(image.get_height() * factor)
        return pygame.transform.scale(image, size)
    elif isinstance(factor, tuple):
        return pygame.transform.scale(image, factor)

def calculate_distance(initialCoordinates=(-1, -1), 
                       endCoordinates=(-1, -1), 
                       initialGridPositions=(-1, -1),
                       endGridPositions=(-1, -1)) -> int:
    """
    Calculates the Euclidean distance between two sets of positions.
    Accepts either coordinates or grid positions, but not both.
    """
    default = (-1, -1)
    isCoordinates = default not in (initialCoordinates, endCoordinates)
    isGridPositions = default not in (initialGridPositions, endGridPositions)

    if isCoordinates and isGridPositions:
        raise Exception("Both gridPositions and coordinates were passed.")
    if not isCoordinates and not isGridPositions:
        raise Exception("Neither gridPositions nor coordinates were passed.")

    if isCoordinates:
        res = addtuples(initialCoordinates, endCoordinates)
    else:
        res = addtuples(initialGridPositions, endGridPositions)

    distance = math.sqrt(res[0] ** 2 + res[1] ** 2)
    return distance

def playGame(AI=False, modelPath: str | None = None, extraModelPath: str | None = None, generation: list[AICar] | None = None):
    """
    Runs the simulation for manual or AI-controlled driving.
    Supports watching pre-trained AIs or new evolved generations.
    """
    global frame
    frame = 0
    i_frame = 0
    grid = Grid(SCREEN_WIDTH)
    grid.loadGrid()

    pygame.init()
    pygame.display.set_caption("   DriverAI")
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    grass = scale_image(images["grass"], (SCREEN_WIDTH, SCREEN_HEIGHT))
    staticImages = [(grass, (0, 0))]

    cars = []
    if not extraModelPath and not generation:
        player_car = PlayerCar(grid)
        cars.append(player_car)

    if AI:
        if not generation:
            ai_car = AICar(grid)
            if modelPath:
                ai_car.load(modelPath)
            cars.append(ai_car)
        if extraModelPath:
            second_ai_car = AICar(grid)
            second_ai_car.load(extraModelPath)
            second_ai_car.x = grid.startingPositions[0][0]
            second_ai_car.y = grid.startingPositions[0][1]
            cars.append(second_ai_car)
        if generation:
            cars += generation

    running = True
    while running:
        frame += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        screen.fill(BLACK)

        keys = pygame.key.get_pressed()
        if keys[pygame.K_f]:
            for car in cars:
                if car.isDeaded:
                    car.resetPosition(grid)
        if keys[pygame.K_i]:
            if frame - 100 > i_frame:
                i_frame = frame
                for car in cars:
                    car.showInputs = not car.showInputs
                grid.showHitboxes = not grid.showHitboxes
        if keys[pygame.K_ESCAPE]:
            running = False

        for car in cars:
            if not car.isDeaded:
                if isinstance(car, AICar):
                    car.movement(frame=frame)
                else:
                    car.movement(keys, frame=frame)

        if all(car.isDeaded for car in cars):
            running = False

        # Optional debug text output
        texts = [
            # f"Speed {player_car.speed:.2f}", 
            # f"Angle {player_car.angleDegrees:.1f}"
        ]

        draw(screen, staticImages, cars, texts, grid)

        # Optional visual aids for debugging AI inputs
        for car in cars:
            if not car.isDeaded and car.showInputs:
                car.getDots(draw=True)
                car.drawLines(screen)
                if isinstance(car, AICar):
                    car.drawInputs(screen)

        pygame.display.update()


running = True
while running:
    # Display logo and instruction
    screen.fill(BLACK)
    screen.blit(images["game_logo"], (SCREEN_WIDTH // 2 - 200, SCREEN_HEIGHT // 2 - 100))
    font = pygame.font.Font(None, 25)
    screen.blit(font.render("Press ESC if stuck", True, WHITE),
                font.render("Press ESC if stuck", True, WHITE).get_rect(midtop=(SCREEN_WIDTH // 2, SCREEN_HEIGHT - 75)))
    font = pygame.font.Font(None, 40)

    # Event handling
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    keys = pygame.key.get_pressed()
    if keys[pygame.K_ESCAPE]:
        time.sleep(0.3)
        if buttonPressed == "menu":
            running = False
        else:
            buttonPressed = "menu"

    # Handle main menu logic and screen transitions
    if buttonPressed == "menu":
        menu_screen()

    elif buttonPressed == "play game1":
        pickMode(screen)

    elif "play game2" in buttonPressed:
        if "manual" in buttonPressed:
            playGame()
            buttonPressed = "play game1"
        elif "ai1" in buttonPressed:
            playGame(AI=True, modelPath="model1.pth")
            buttonPressed = "play game1"
        elif "ai2" in buttonPressed:
            playGame(AI=True, modelPath="model2.pth")
            buttonPressed = "play game1"
        elif "AIshowdown" in buttonPressed:
            playGame(AI=True, modelPath="model1.pth", extraModelPath="model2.pth")

    elif buttonPressed == "train ai1":
        pickAI(screen)

    elif "train ai2" in buttonPressed:
        if "new" in buttonPressed:
            overrideAI(screen)
        elif "override1" in buttonPressed:
            print("got here")
            train(screen, saveModelPath="model1.pth")
            buttonPressed = "train ai1"
        elif "override2" in buttonPressed:
            train(screen, saveModelPath="model2.pth")
            buttonPressed = "train ai1"
        elif "model1" in buttonPressed:
            train(screen, saveModelPath="model1.pth", loadModelPath="model1.pth")
            buttonPressed = "train ai1"
        elif "model2" in buttonPressed:
            train(screen, saveModelPath="model2.pth", loadModelPath="model2.pth")
            buttonPressed = "train ai1"

    elif buttonPressed == "edit track":
        editTrack(screen)
        buttonPressed = "menu"

    elif buttonPressed == "quit":
        running = False

    pygame.display.update()

pygame.quit()
