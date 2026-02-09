# aims: 
# implement neural network
# train the AI.

import random
from sqlite3 import Row
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pygame
from pygame.surface import SurfaceType
import math
from functools import cache

# screen dimensions
screen_width = 1278
screen_height = 720

# AI part
isNew = False
isTraining = False
isPygameIncluded = True

# colours
red = (255,0,0)
green = (0,255,0)
blue = (0,0,255)
black = (0,0,0)
white = (255,255,255)

images = {
  "player_car": pygame.image.load("Images/player_car.png"),
  "car_thats_deaded": pygame.image.load("Images/car_thats_deaded.png"),
  "AI_car": pygame.image.load("Images/AI_car.png"),
  "grass": pygame.image.load("Images/grass.png")
}

@cache
def line_intersection(p1, p2, p3, p4) -> tuple | None:
  x1, y1 = p1
  x2, y2 = p2
  x3, y3 = p3
  x4, y4 = p4

  denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
  if denom == 0:
    return None

  px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
  py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom

  # Check if the intersection is within the line segments
  if (min(x1, x2) <= px <= max(x1, x2) and
      min(y1, y2) <= py <= max(y1, y2) and
      min(x3, x4) <= px <= max(x3, x4) and
      min(y3, y4) <= py <= max(y3, y4)):
      return (px, py)
  return None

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
        dist = (p1[0] - intersection[0]) ** 2 + (p1[1] - intersection[1]) ** 2 # squared distance for efficiency
        if dist < min_dist:
          min_dist = dist
          closest_point = intersection

    closest_points.append(closest_point)
    distances.append(math.sqrt(min_dist))

  return closest_points, distances

@cache
def do_lines_intersect(p1, p2, p3, p4):

  def cross(o, a, b):
      return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

  # Check if segments p1p2 and p3p4 intersect
  return (cross(p1, p3, p4) * cross(p2, p3, p4) < 0) and (cross(p3, p1, p2) * cross(p4, p1, p2) < 0)

@cache
def rotate(theta, delta:tuple):
  newDeltaX = delta[0] * math.cos(theta) - delta[1] * math.sin(theta)
  newDeltaY = delta[0] * math.sin(theta) + delta[1] * math.cos(theta)
  return newDeltaX, newDeltaY

@cache
def addtuples(tupleOne, tupleTwo) -> tuple:
  result = tuple(map(lambda i, j: i + j, tupleOne, tupleTwo))
  return result

def createDot(center:tuple, draw =False, screen: SurfaceType | None = None, color = red) -> SurfaceType: 
  circ = pygame.Surface((10, 10),pygame.SRCALPHA)
  pygame.draw.circle(circ, color=color, center=(5,5), radius = 5, width=100)
  if draw and type(screen) is SurfaceType:
    screen.blit(circ, center)
  return circ

def createText(text, x, y):
  font = pygame.font.Font('freesansbold.ttf', 24)
  text = font.render(text, True, white)
  textRect = text.get_rect()
  textRect.center = (x, y)
  return text, textRect

def draw(screen, images: list, cars, texts, grid):
  for image, position in images:
    screen.blit(image, position)

  grid.draw(screen)

  for i, text in enumerate(texts):
    textProperties = createText(text, screen_width // 10, screen_height // 16 * (i+1))
    screen.blit(textProperties[0], textProperties[1])

  for car in cars:
    car.draw_around_center(screen)

def scale_image(image, factor: float | tuple) -> SurfaceType:
  if isinstance(factor, float):
    size = round(image.get_width() * factor), round(image.get_height() * factor)
    return pygame.transform.scale(image, size)
  elif isinstance(factor, tuple):
    return pygame.transform.scale(image, factor)

@cache
def addGridPositions(gridPos1:tuple, gridPos2:tuple, subtract = False) -> tuple:
  if subtract:
    rowIndex = gridPos1[0] - gridPos2[0]
    columnIndex = gridPos1[1] - gridPos2[1]
  else:
    rowIndex = gridPos1[0] + gridPos2[0]
    columnIndex = gridPos1[1] + gridPos2[1]
  return rowIndex, columnIndex

def calculate_distance(initialCoordinates = (-1,-1), 
                       endCoordinates = (-1,-1), 
                       initialGridPositions = (-1,-1),
                       endGridPositions = (-1,-1)) -> int:
  default = (-1,-1)
  isCoordinates = False
  isGridPositions = False
  if default not in (initialCoordinates, endCoordinates):
    isCoordinates = True
  if default not in (initialGridPositions, endGridPositions):
    isGridPositions = True
  if isCoordinates and isGridPositions:
    raise Exception("both gridPositions and coordinates passed in to this function")
  if (not isCoordinates) and (not isGridPositions):
    raise Exception("neither gridPositions nor coordinates passed in to this function")
  if isCoordinates:
    res = addtuples(initialCoordinates, endCoordinates)
  elif isGridPositions:
    res = addtuples(initialGridPositions, endGridPositions)
  distance = math.sqrt(res[0]**2, res[1]**2)
  return distance

class TrackAgent(nn.Module): # this was copied
  def __init__(self, input_dim=6, hidden_dim=64, output_dim=4):
    super(TrackAgent, self).__init__()
    self.fc1 = nn.Linear(input_dim, hidden_dim)
    self.fc2 = nn.Linear(hidden_dim, hidden_dim)
    self.out = nn.Linear(hidden_dim, output_dim)

  def forward(self, x):
    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    return self.out(x)
    
class Car:
  def __init__(self, grid):
    self.showInputs = False
    self.squareWidth =50*grid.cellWidth*grid.numColumns/screen_width
    self.width = 0.4 * self.squareWidth
    self.height = self.width * 2.5
    self.x = 375.
    self.y = 500.
    self.speed = 0.
    self.acceleration = -0.01
    self.top_speed = 2.0
    self.lastMovedFrame = 0
    self.isReversing = False
    self.angleDegrees = float(0) if grid.startingPositions[2] else float(90)
    self.angleRadians = float(0) if grid.startingPositions[2] else float(3.14159/2)
    self.angleAcceleration = 1.
    self.centre = self.x + 0.5 * self.squareWidth, self.y + 0.5 * self.squareWidth
    self.cornerDeltas = [(-self.width/2, -self.height/2), # top left - all needs editing
                         (-self.width/2, self.height/2), # bottom left
                         (self.width/2, self.height/2), # bottom right
                         (self.width/2, -self.height/2)] # top right
    self.originDelta = (0, -self.height/2+5)
    self.corners = [addtuples(self.centre, self.cornerDeltas[0]),
                    addtuples(self.centre, self.cornerDeltas[1]),
                    addtuples(self.centre, self.cornerDeltas[2]),
                    addtuples(self.centre, self.cornerDeltas[3])]
    self.lines = [(addtuples(self.corners[0], (5, 5)), addtuples(self.corners[1], (5, 5))), # (x1 y1), (x2 y2)
                  (addtuples(self.corners[1], (5, 5)), addtuples(self.corners[2], (5, 5))),
                  (addtuples(self.corners[2], (5, 5)), addtuples(self.corners[3], (5, 5))),
                  (addtuples(self.corners[3], (5, 5)), addtuples(self.corners[0], (5, 5)))]
    self.grid = grid
    self.origin = addtuples(self.centre, (5, -self.height/2+5))
    self.inputLines = ()
    self.isDeaded = False
    self.loadImage()

  def becomeDeaded(self):
    if self.isDeaded:
      return
    self.isDeaded = True
    if self.isDeaded:
      self.loadImage()

  def loadImage(self):
    image = images["car_thats_deaded"] if self.isDeaded else images["player_car"]
    self.image = scale_image(image, (self.squareWidth, self.squareWidth))

  def isInTrack(self):
    if not (all(self.isCornersInTrack()) and all(self.isLinesInTrack())):
      self.becomeDeaded()
    return not self.isDeaded

  def drawLines(self, screen):
    colourMatch = {
      False : red,
      True: green
    }
    linesInTracks = self.isLinesInTrack()
    colours = [colourMatch[linesInTracks[0]],
               colourMatch[linesInTracks[1]],
               colourMatch[linesInTracks[2]],
               colourMatch[linesInTracks[3]]]
    surface = pygame.Surface((screen.get_width(), screen.get_height()), pygame.SRCALPHA)
    pygame.draw.line(surface, colours[0], self.lines[0][0], self.lines[0][1], 2) # left
    pygame.draw.line(surface, colours[1], self.lines[1][0], self.lines[1][1], 2) # bottom
    pygame.draw.line(surface, colours[2], self.lines[2][0], self.lines[2][1], 2) # right
    pygame.draw.line(surface, colours[3], self.lines[3][0], self.lines[3][1], 2) # top
    screen.blit(surface, (0,0))

  def updateLines(self):
    dot_offset = (5,5)
    corrected_coordinates = []
    for corner in self.corners:
      corrected_coordinates.append(addtuples(corner, dot_offset))

    self.lines = [(corrected_coordinates[0], corrected_coordinates[1]), 
                  (corrected_coordinates[1], corrected_coordinates[2]),
                  (corrected_coordinates[2], corrected_coordinates[3]),
                  (corrected_coordinates[3], corrected_coordinates[0]),
                 ]

  def getDots(self, draw = False, screen : SurfaceType | None = None):
    colours = []
    for boolean in self.isCornersInTrack():
      if boolean:
        colours.append(green)
      else:
        colours.append(red)
    for i in range(len(colours)):
      createDot(self.corners[i], draw= draw, screen = screen, color = colours[i])
    createDot(self.centre, draw= draw, screen = screen, color = blue)
    createDot(addtuples(self.origin, (-5,-5)), draw= draw, screen = screen, color = blue)



    return self.corners

  def getTracks(self) -> tuple: # returns (track, rowIndex, columnIndex)
    tracks = []
    for corner in self.corners: 
      pieceRowIndex, pieceColumnIndex = self.grid.getGridPosition(corner)
      piece = self.grid.grid[pieceRowIndex][pieceColumnIndex]
      if type(piece) is Track and piece not in tracks:
        tracks.append((piece, pieceRowIndex, pieceColumnIndex))
    return tuple(tracks)

  def isCornersInTrack(self) -> tuple[bool, ...]: # corners only
    # this returns a tuple that indicates which corners are within the track
    cornersInTrack = [bool()]*4
    for trackTuple in self.getTracks():
      for i in range(len(self.corners)):
        x, y = self.grid.getCoordinates((trackTuple[1],trackTuple[2]))
        trackRect = pygame.Rect(x, y, self.grid.cellWidth, self.grid.cellWidth)
        if not cornersInTrack[i]:
          cornersInTrack[i] = trackRect.collidepoint(self.corners[i])
    return tuple(cornersInTrack)

  def isLinesInTrack(self) -> tuple[bool, ...]: 
    left_line = self.lines[0]  # Left side of the car (Line 1)
    bottom_line = self.lines[1]  # Bottom side of the car (Line 2)
    right_line = self.lines[2]  # Right side of the car (Line 3)
    top_line = self.lines[3]  # Top side of the car (Line 4)

    leftInTrack = True
    bottomInTrack = True
    rightInTrack = True
    topInTrack = True

    for grid_line in self.grid.lines:
      if do_lines_intersect(left_line[0], left_line[1], grid_line[0], grid_line[1]):
        leftInTrack = False

      if do_lines_intersect(bottom_line[0], bottom_line[1], grid_line[0], grid_line[1]):
        bottomInTrack = False

      if do_lines_intersect(right_line[0], right_line[1], grid_line[0], grid_line[1]):
        rightInTrack = False

      if do_lines_intersect(top_line[0], top_line[1], grid_line[0], grid_line[1]):
        topInTrack = False

    return (leftInTrack, bottomInTrack, rightInTrack, topInTrack)

  def updateCorners(self):
    self.centre = self.x + 0.45 * self.squareWidth, self.y + 0.46 * self.squareWidth

    rotationDeltas = []
    for delta in self.cornerDeltas:
      newCorner = rotate(self.angleRadians, delta)
      rotationDeltas.append(newCorner)

    for i, delta in enumerate(rotationDeltas):
      self.corners[i] = addtuples(delta, self.centre)

    delta = rotate(self.angleRadians, self.originDelta)
    self.origin = addtuples(self.centre, delta)

  def changeAngle(self, direction: str):
    if self.angleDegrees + self.angleAcceleration < 0.:
      self.angleDegrees += 360.
    elif self.angleDegrees + self.angleAcceleration > 360.:
      self.angleDegrees -= 360.

    turningCoefficient = 1
    cubic = lambda x : (x**3)/281250 - (x**2)/1500 + 2*x/75 + 25/36
    rootx = lambda x : math.sqrt(x/25)
    percentageSpeed = self.speed/self.top_speed*100
    if percentageSpeed >= 0:
      if percentageSpeed < 25:
        turningCoefficient = rootx(percentageSpeed)
      else:
        turningCoefficient = cubic(percentageSpeed)
    elif percentageSpeed < 0:
      if -percentageSpeed <25:
        turningCoefficient = rootx(-percentageSpeed)
      else:
        turningCoefficient = cubic(-percentageSpeed)
    if direction == "left":
      self.angleDegrees -= self.angleAcceleration * turningCoefficient
    elif direction == "right": 
      self.angleDegrees += self.angleAcceleration * turningCoefficient
    self.angleRadians = math.radians(self.angleDegrees)

  def changeSpeed(self, changeToSpeed, frame):
    if self.speed + changeToSpeed > self.top_speed:
      self.speed = self.top_speed
    elif self.speed + changeToSpeed < -self.top_speed:
      self.speed = -self.top_speed
    else:
      self.speed = round(self.speed + changeToSpeed, 4)

    # allows the car to stop 
    if -self.speed > 0:
      self.isReversing = False
    if -self.speed < 0 and changeToSpeed <0:
      self.isReversing = True
    if frame - self.lastMovedFrame > 9 and changeToSpeed < 0:
      self.isReversing = True
    elif round(self.speed,2) > 0.0 and round(self.speed,2) < 0.15 and changeToSpeed > 0 and not self.isReversing:
      self.speed = 0

  def draw_around_center(self, screen):
    rotated_image = pygame.transform.rotate(self.image, -self.angleDegrees)
    new_rect = rotated_image.get_rect(center=self.image.get_rect(topleft=(self.x, self.y)).center)
    screen.blit(rotated_image, new_rect.topleft)

class PlayerCar(Car):
  def __init__(self, grid):
    super().__init__(grid)
    self.distances = []
    self.x = grid.startingPositions[0][0]
    self.y = grid.startingPositions[0][1]

  def resetPosition(self, grid):
    if self.isDeaded:
      self.x, self.y = grid.startingPositions[0]
      self.speed = 0.
      self.pastSpeeds = [0.]*30
      self.angleDegrees = 0.
      self.angleRadians = 0.
      self.isDeaded = False
      self.loadImage()

  def movement(self, keys, frame:int ):
    moved = False
    self.lastMovedFrame += frame if self.speed != 0 else 0

    if keys[pygame.K_w] or keys[pygame.K_UP]:
      self.changeSpeed(self.acceleration, frame)
      moved = True
    elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
      moved = True
      if -self.speed > 0:
        self.changeSpeed(-self.acceleration * 2, frame)
      else:
        self.isReversing = True
        self.changeSpeed(-self.acceleration * 0.5, frame)

    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
      self.changeAngle("left")
    elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
      self.changeAngle("right")

    # slow-down
    if -self.speed != 0 and not moved:
      if self.isReversing:
        self.changeSpeed(self.acceleration/2, frame)
      else:
        if -self.speed >= (self.top_speed*2/3): # 66%+ speed
          self.changeSpeed(-self.acceleration/3.3, frame)
        elif -self.speed >= (self.top_speed/3): # 33%+ speed
          self.changeSpeed(-self.acceleration/3, frame)
        elif -self.speed < (self.top_speed/3): # less than 33% speed
          self.changeSpeed(-self.acceleration/2.8, frame)

    self.x += math.sin(2*math.pi - self.angleRadians) * self.speed
    self.y += math.cos(2*math.pi - self.angleRadians) * self.speed

    # Keep block within screen bounds
    self.x = max(0, min(self.x, screen_width - self.width))
    self.y = max(0, min(self.y, screen_height - self.height))

    #update stuff here

    self.updateCorners()
    self.updateLines()
    self.isInTrack()

class AICar(Car):
  def __init__(self, grid):
    super().__init__(grid)
    self.closest_points = [[],[]]
    self.gridPos = grid.finishGridPosition
    self.x = grid.startingPositions[1][0]
    self.y = grid.startingPositions[1][1]
    self.agent = TrackAgent()
    self.fitness = 0
    #self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=0.001)

  def load(self, filename):
    self.agent.load_state_dict(torch.load(filename))

  def save(self, filename):
    torch.save(self.agent.state_dict(), filename)

  def copy_from(self, parent): # copies the weights of the parent
    self.agent.load_state_dict(parent.agent.state_dict())

  def mutate(self, mutation_rate=0.1):
    with torch.no_grad():
      for param in self.agent.parameters():
        if random.random() < mutation_rate:
          param += torch.randn_like(param) * 0.05  # Smaller mutation steps

  def isNewGridPos(self) -> tuple[bool, bool]:
    oldGridPos = self.gridPos
    self.gridPos = self.grid.getGridPosition(self.centre)
    return (self.gridPos != oldGridPos and not self.isReversing, self.gridPos == self.grid.finishGridPosition)

  def reward_function(self):
    reward = 0
    
    if self.isDeaded:
      reward -= 100
    if self.speed == 0:
      reward -= 2
    if self.isNewGridPos()[0]:
      reward += 50
    if self.isReversing:
      reward -= 10
    self.fitness += reward
    return reward

  def resetPosition(self, grid): # pygame-only function
    if self.isDeaded:
      self.x, self.y = grid.startingPositions[1]
      self.speed = 0.
      self.pastSpeeds = [0.]*30
      self.angleDegrees = 0.
      self.angleRadians = 0.
      self.isDeaded = False
      self.loadImage()

  def getOutputs(self, inputs: list):
    state_tensor = torch.tensor(inputs, dtype=torch.float32)
    with torch.no_grad():
      action_values = self.agent(state_tensor)
    action = int(torch.argmax(action_values).item())
    return action

  def getInputs(self) -> list[float]:
    if self.isDeaded:
      raise Exception("Outside of track. Make sure movement is not called when car is deaded.")

    distances = []

    # gets lines
    startPos = self.origin
    maxLength = screen_width * 1.2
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

    isHeuristic = [False] * 5
    for i in range(len(distances)): # heuristic for missing lines
      if distances[i] == float("inf"):
        previousDist = distances[i-1] if i > 0 else None
        nextDist = distances[i+1] if i < 4 else None

        neighbours = [dist for dist in (previousDist, nextDist) if isinstance(dist, float) and dist != float("inf")]
        if len(neighbours) > 0:
          # distances[i] = sum(neighbours) / len(neighbours) # arithmetic mean
          distances[i] = math.prod(neighbours)**(1/len(neighbours)) # geometric mean
        else:
          validDistances = [dist for dist in distances if dist != float("inf")]
          try:
            distances[i] = sum(validDistances) / len(validDistances)
          except ZeroDivisionError:
            distances[i] = 0
        isHeuristic[i] = True

        self.closest_points[0][i] = (startPos[0] + distances[i] * math.cos(angles[i]), 
                             startPos[1] + distances[i] * math.sin(angles[i])) 
    self.closest_points[1] = isHeuristic

    for i in range(len(distances)):
      distances[i] = distances[i]/maxLength

    return list(distances)

  def drawInputs(self, screen): # pygame only method
    self.inputLines = []
    for point in self.closest_points[0]:
      self.inputLines.append((self.origin, point))
    self.inputLines = tuple(self.inputLines)
    if draw:
      for i in range(len(self.inputLines)):
        colour = black if self.closest_points[1][i] else white
        pygame.draw.line(screen, colour, self.inputLines[i][0], self.inputLines[i][1], width=2)

  def loadImage(self): # pygame only method
    image = images["car_thats_deaded"] if self.isDeaded else images["AI_car"]
    self.image = scale_image(image, (self.squareWidth, self.squareWidth))

  def movement(self, frame):
    moved = False
    self.lastMovedFrame += frame if self.speed != 0 else 0

    inputs = self.getInputs()
    inputs.append(self.speed)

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
      if -self.speed > 0:
        self.changeSpeed(-self.acceleration * 2, frame)
      else:
        self.isReversing = True
        self.changeSpeed(-self.acceleration * 0.5, frame)

    # slow-down
    if -self.speed != 0 and not moved:
      if self.isReversing:
        self.changeSpeed(self.acceleration/2, frame)
      else:
        if -self.speed >= (self.top_speed*2/3): # 66%+ speed
          self.changeSpeed(-self.acceleration/3.3, frame)
        elif -self.speed >= (self.top_speed/3): # 33%+ speed
          self.changeSpeed(-self.acceleration/3, frame)
        elif -self.speed < (self.top_speed/3): # less than 33% speed
          self.changeSpeed(-self.acceleration/2.8, frame)

    self.x += math.sin(2*math.pi - self.angleRadians) * self.speed
    self.y += math.cos(2*math.pi - self.angleRadians) * self.speed

    # Keep block within screen bounds
    self.x = max(0, min(self.x, screen_width - self.width))
    self.y = max(0, min(self.y, screen_height - self.height))

    #update stuff here

    self.updateCorners()
    self.updateLines()
    self.isInTrack()
    
    self.reward_function()

  def becomeDeaded(self):
    if self.isDeaded:
      return
    self.isDeaded = True
    if isPygameIncluded:
      self.loadImage()

class Grid:
  def __init__(self, totalWidth: int) -> None:
    self.numColumns = 16
    self.numRows = 9
    self.cellWidth : int = totalWidth // self.numColumns
    # grid[row, column]
    self.grid : list[list[str | Track]]= [["None" for _ in range(self.numRows)] for _ in range(self.numColumns)]
    self.hasFinishLine = False
    self.finishGridPosition = (None, None)
    self.numOfTracks = 0
    self.tracks = {
    "bendyL&D" : Track("bendyL&D", False, 
      scale_image(pygame.image.load("Images/bendy track L&D.png"),
                  (self.cellWidth, self.cellWidth))),
    "bendyL&U": Track("bendyL&U", False, 
    scale_image(pygame.image.load("Images/bendy track L&U.png"),
              (self.cellWidth, self.cellWidth))),
    "bendyR&D": Track("bendyR&D", False, 
     scale_image(pygame.image.load("Images/bendy track R&D.png"),
                 (self.cellWidth, self.cellWidth))),
    "bendyR&U": Track("bendyR&U", False, 
    scale_image(pygame.image.load("Images/bendy track R&U.png"),
               (self.cellWidth, self.cellWidth))),
    "finishHorizontal": Track("finishHorizontal", False, 
            scale_image(pygame.image.load("Images/finish line horizontal.png"),
                        (self.cellWidth, self.cellWidth))),
    "finishVertical": Track("finishVertical", True, 
          scale_image(pygame.image.load("Images/finish line vertical.png"),
                      (self.cellWidth, self.cellWidth))),
    "straightHorizontal": Track("straightHorizontal", False, 
              scale_image(pygame.image.load("Images/straight track horizontal.png"),
                          (self.cellWidth, self.cellWidth))),
    "straightVertical": Track("straightVertical", True, 
            scale_image(pygame.image.load("Images/straight track vertical.png"),
                        (self.cellWidth, self.cellWidth)))
    }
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
    self.linesSurface = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA) # surface of lines
    self.lines = [] #list of lines: ((x1, y1), (x2, y2))
    self.boundaryLinesSurface = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA) # surface of lines
    self.boundaryLines = [] # list of boundary lines: ((x1, y1), (x2, y2))
    self.startingPositions = [tuple(), tuple(), bool()]
    self.showHitboxes = False

  def rotateTrack(self, trackName):
    time.sleep(0.2)
    return self.rotationMap.get(trackName, trackName)

  def saveGrid(self):
    output = []
    transposed_grid = [[self.grid[col][row] \
                     for col in range(len(self.grid))]\
                     for row in range(len(self.grid[0]))]

    for j, row in enumerate(transposed_grid):
      line = ""
      for i, word in enumerate(row):
        if type(word) is Track:
          word = word.type
        line += f"{word}"
        if i+1 != len(row):
          line += " "
        elif j+1 != len(transposed_grid):
          line += "\n"
      output.append(line)

    with open("grid.txt", "w") as file:
      for line in output:
        file.write(line)

  def loadGrid(self):
    #reset grid
    self.grid = [["None" for _ in range(self.numRows)] for _ in range(self.numColumns)]
    self.hasFinishLine = False
    self.finishGridPosition = (None, None)
    self.numOfTracks = 0 

    with open("grid.txt", "r") as file:
      lines = file.readlines()

    savedGrid = [line.split() for line in lines]
    numOfRows = len(savedGrid)
    numOfColumns = len(savedGrid[0]) if numOfRows > 0 else 0

    if numOfRows != self.numRows or numOfColumns != self.numColumns:
      raise Exception(f"Invalid grid size\n \
      numRows = {numOfRows} | self.numRows = {self.numRows} \n \
      numOfColumns = {numOfColumns} | self.numColumns = {self.numColumns}")

    for rowIndex, row in enumerate(savedGrid):
      for columnIndex, cell in enumerate(row):
        self.addTrack(cell, (columnIndex, rowIndex), isGridPosition=True)

    self.isValidTrack()

  def draw(self, screen):
    for rowIndex, row in enumerate(self.grid):
      for columnIndex, track in enumerate(row):
        if type(track) is Track:
          screen.blit(track.image, self.getCoordinates((rowIndex, columnIndex)))

    #drawing lines
    if self.showHitboxes:
      screen.blit(self.linesSurface,(0,0))
      screen.blit(self.boundaryLinesSurface,(0,0))

  def isValidTrack(self) -> tuple[bool, str]:
    if not self.hasFinishLine:
      return False, "There is no finish line"
    path = [] # list of gridPositions
    pastDirections = [] # list of UP DOWN...
    path.append(self.finishGridPosition)
    pathIndex = 0
    directions = {
      "UP" : (0, -1),
      "DOWN":(0, 1),
      "LEFT":(-1, 0),
      "RIGHT":(1, 0) }
    numOfTracks = 0
    while True:
      if pathIndex == (self.numColumns * self.numRows) + 1:
        return False, "The path is too long"
      rowIndex = path[pathIndex][0]
      columnIndex = path[pathIndex][1]
      track = self.grid[rowIndex][columnIndex]

      if track == "None":
        return False, "The track is not connected"
      numOfTracks += 1
      if pathIndex != 0:
        if "finish" in track.type:
          return numOfTracks -1 == self.numOfTracks, "You have a disconnected track."
        direction = track.getLeadsTo(pastDirections[pathIndex-1])
      else:
        direction = track.getLeadsTo()
      pastDirections.append(direction)
      if track.isOutOfRange(path[pathIndex], direction):
        return False, "The track goes out of the grid. Please reset."
      nextGridPos = addGridPositions(path[pathIndex], directions[direction])
      path.append(nextGridPos)
      pathIndex += 1

  def addTrack(self, trackName: str, coordinates: tuple[int,int], isGridPosition = False) -> bool:
    if trackName == "None" or trackName == "delete":
      return False
    track = self.tracks.get(trackName)      
    if "finish" in track.type and self.hasFinishLine:
      return False
    if isGridPosition:
      rowIndex, columnIndex = coordinates
    else:
      try:
        rowIndex, columnIndex = self.getGridPosition(coordinates)
      except Exception:
        return False
    try:
      if self.grid[rowIndex][columnIndex] != "None":
        return False
      else:
        self.grid[rowIndex][columnIndex] = track
        self.numOfTracks += 1

        surface, linesCoordinates, boundarySurface, boundaryLines = \
        track.createLines(self.getCoordinates((rowIndex, columnIndex)), self.cellWidth)

        self.linesSurface.blit(surface, (0,0))
        for line in linesCoordinates: # line is ((x1, y1), (x2, y2))
          self.lines.append(line)

        if "bendy" in track.type:
          self.boundaryLinesSurface.blit(boundarySurface, (0,0))
          for line in boundaryLines: # line is ((x1, y1), (x2, y2))
            self.boundaryLines.append(line)

        if "finish" in track.type:
          self.hasFinishLine = True
          self.finishGridPosition = rowIndex, columnIndex
          if track.isVertical:
            self.startingPositions[0] = addtuples(self.getCoordinates(self.finishGridPosition), (0, self.cellWidth*240/590))
            self.startingPositions[1] = addtuples(self.getCoordinates(self.finishGridPosition), (self.cellWidth*110/350, self.cellWidth*300/590))
            self.startingPositions[2] = True
          else:
            self.startingPositions[0] = addtuples(self.getCoordinates(self.finishGridPosition), (self.cellWidth*-20/820, self.cellWidth*-15/485))
            self.startingPositions[1] = addtuples(self.getCoordinates(self.finishGridPosition), (self.cellWidth*-70/820, self.cellWidth*190/485))
            self.startingPositions[2] = False
        
        return True
    except IndexError:
      return False

  def removeTrack(self, coordinates) -> bool:
    try:
      rowIndex, columnIndex = self.getGridPosition(coordinates)
    except Exception:
      return False
    if self.grid[rowIndex][columnIndex] == "None":
      return True
    else:
      if "finish" in self.grid[rowIndex][columnIndex].type:
        self.hasFinishLine, self.finishGridPosition, self.isFinishLineVertical = False, (None, None), None
      self.grid[rowIndex][columnIndex] = "None"
      self.numOfTracks -= 1
      return True

  def getGridPosition(self, coordinates) -> tuple:
    if coordinates[0] > self.cellWidth * self.numColumns or coordinates[1] > self.cellWidth * self.numRows:
      raise Exception("The coordinates are not on the screen.")
    x, y = coordinates[0], coordinates[1]
    rowIndex = x // self.cellWidth
    columnIndex = y // self.cellWidth
    return int(rowIndex), int(columnIndex)

  def getCoordinates(self, gridPosition: tuple[int,int]) -> tuple:
    x = gridPosition[0] * self.cellWidth
    y = gridPosition[1] * self.cellWidth
    if max(x, y) > self.cellWidth * max(self.numRows, self.numColumns):
      raise Exception("x or y coordinate is out of range of screen")
    return x, y

class Track:
  def __init__(self, type, isVertical, image) -> None:
    self.type = type
    self.isVertical = isVertical
    self.leadsTo : list[str] = []
    self.image = image
    self.flip = { "LEFT":"RIGHT",
                  "RIGHT":"LEFT",
                  "UP": "DOWN",
                  "DOWN": "UP",
                  "Default": "Default" }

  def isOutOfRange(self, gridPositions: tuple, direction: str) -> bool:
    directions = {
      "UP" : (-1, 0),
      "DOWN":(1, 0),
      "LEFT":(0, -1),
      "RIGHT":(0, 1) }
    return min(addGridPositions(gridPositions, directions[direction])) < 0

  def getLeadsTo(self, cameFrom = "Default") -> str:
    cameFrom = self.flip[cameFrom]
    if len(self.leadsTo) != 0:
      self.leadsTo = []
    if "straight" in self.type:
      if self.isVertical or "Vertical" in self.type:
        self.leadsTo = ["UP", "DOWN"]
      else:
        self.leadsTo = ["LEFT", "RIGHT"]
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
      if self.isVertical or "Vertical" in self.type:
        self.leadsTo = ["UP"]
      else:
        self.leadsTo = ["DOWN"]
    return self.leadsTo[0]

  def createLines(self, coordinates: tuple, trackWidth) -> tuple[SurfaceType, list, SurfaceType, list]: # type: ignore
    surface = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA)
    boundarySurface = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA)

    start_pos, end_pos = coordinates, coordinates
    bStart_pos, bEnd_pos = coordinates, coordinates
    vectors = [(370*trackWidth/500 - 10, 0), 
               (0, 370*trackWidth/500 - 10)]
    lines = []
    boundaryLines = []

    if "Vert" in self.type:
      for i in range(2):
        start_pos = addtuples(coordinates, (trackWidth*i, 0))
        end_pos = addtuples(coordinates, (trackWidth*i, trackWidth-0))
        lines.append((start_pos, end_pos))
        pygame.draw.line(surface, blue, start_pos, end_pos, 2)

    elif "Hori" in self.type:
      for i in range(2):
        start_pos = addtuples(coordinates, (0, trackWidth*i))
        end_pos = addtuples(coordinates, (trackWidth, trackWidth*i))
        lines.append((start_pos, end_pos))
        pygame.draw.line(surface, blue, start_pos, end_pos, 2)

    elif "R&D" in self.type:
      start_pos, end_pos = list(map(addtuples, vectors, (start_pos, end_pos)))
      lines.append((start_pos,end_pos))
      pygame.draw.line(surface, blue, start_pos, end_pos, 2)

      # boundary stuff
      for i in range(2):
        bStart_pos = coordinates
        if i == 0:
          bEnd_pos = addtuples(coordinates, (trackWidth, 0))
        else:
          bEnd_pos = addtuples(coordinates, (0, trackWidth))
        boundaryLines.append((bStart_pos, bEnd_pos))
        pygame.draw.line(boundarySurface, red, bStart_pos, bEnd_pos, 2)

    elif "R&U" in self.type:
      start_pos, end_pos = addtuples(coordinates, (0, trackWidth - vectors[0][0])), \
                           addtuples(coordinates, (vectors[0][0], trackWidth))
      lines.append((start_pos,end_pos))
      pygame.draw.line(surface, blue, start_pos, end_pos, 2)

      # boundary stuff
      for i in range(2):
        bStart_pos = addtuples(coordinates, (0, trackWidth))
        if i == 0:
          bEnd_pos = coordinates
        else:
          bEnd_pos = addtuples(coordinates, (trackWidth, trackWidth))
        boundaryLines.append((bStart_pos, bEnd_pos))
        pygame.draw.line(boundarySurface, red, bStart_pos, bEnd_pos, 2)

    elif "L&U" in self.type:
      start_pos, end_pos = addtuples(coordinates, (trackWidth, trackWidth- vectors[0][0])), \
                            addtuples(coordinates, (trackWidth - vectors[0][0], trackWidth))
      lines.append((start_pos,end_pos))
      pygame.draw.line(surface, blue, start_pos, end_pos, 2)

      # boundary stuff
      for i in range(2):
        bStart_pos = addtuples(coordinates, (trackWidth, trackWidth))
        if i == 0:
          bEnd_pos = addtuples(coordinates, (0, trackWidth))
        else:
          bEnd_pos = addtuples(coordinates, (trackWidth, 0))
        boundaryLines.append((bStart_pos, bEnd_pos))
        pygame.draw.line(boundarySurface, red, bStart_pos, bEnd_pos, 2)

    elif "L&D" in self.type:
      start_pos, end_pos = addtuples(coordinates, (trackWidth - vectors[0][0], 0)), \
                            addtuples(coordinates, (trackWidth, vectors[0][0]))
      lines.append((start_pos,end_pos))
      pygame.draw.line(surface, blue, start_pos, end_pos, 2)

      # boundary stuff
      for i in range(2):
        bStart_pos = addtuples(coordinates, (trackWidth, 0))
        if i == 0:
          bEnd_pos = coordinates
        else:
          bEnd_pos = addtuples(coordinates, (trackWidth, trackWidth))
        boundaryLines.append((bStart_pos, bEnd_pos))
        pygame.draw.line(boundarySurface, red, bStart_pos, bEnd_pos, 2)

    else:
      print("a track was added that isnt any type checked")

    return surface, lines, boundarySurface, boundaryLines

def playGame(AI = False, modelPath : str | None = None, extraModelPath: str | None = None, generation: list[AICar] | None = None):
  global frame
  frame = 0
  i_frame = 0
  grid = Grid(screen_width)
  grid.loadGrid()
  pygame.init()
  pygame.display.set_caption("   DriverAI")
  screen = pygame.display.set_mode((screen_width, screen_height))
  grass = scale_image(images["grass"], (screen_width, screen_height))
  staticImages = [(grass,(0,0))]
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
    frame+=1
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        running = False
    
    # Clear the screen & console
    screen.fill(black) 
    # print('\033[2J\033[H')

    keys = pygame.key.get_pressed()
    if keys[pygame.K_f]:
      for car in cars:
        if car.isDeaded:
          car.resetPosition(grid)
    if keys[pygame.K_i]:
      if frame-100 > i_frame:
        i_frame = frame
        for car in cars:
          car.showInputs = True if not car.showInputs else False
        grid.showHitboxes = True if not grid.showHitboxes else False
    if keys[pygame.K_ESCAPE]:
      running = False

    for car in cars:
      if not car.isDeaded:
        if isinstance(car, AICar):
          car.movement(frame=frame)
        else:
          car.movement(keys, frame = frame)
    if all([car.isDeaded for car in cars]):
      running = False

    # create text
    texts = [
            # f"Speed {player_car.speed:.2f}", 
            # f"Angle {player_car.angleDegrees:.1f}"
            ]

    # draw stuff here 
    draw(screen, staticImages, cars, texts, grid)
    for car in cars:
      if not car.isDeaded:
        if car.showInputs:
          car.getDots(draw = True) # stop drawing on final version
          car.drawLines(screen) # can remove on final version
          if isinstance(car, AICar): 
            car.drawInputs(screen) # can remove on final version
    
    pygame.display.update()

def trainAI(saveModelPath, loadModelPath : str | None = None):
  grid = Grid(screen_width)
  grid.loadGrid()
  try:
    numCars = 20
    cars = [AICar(grid) for _ in range(numCars)]

    for car in cars:
      if loadModelPath:
        car.load(loadModelPath)    
      car.agent.train()
    
    numOfFrames = 300
    for generation in range(1000): 
      print(f"Generation {generation + 1}")
      
      for car in cars:
        car.fitness = 0  # reset fitness each generation

      print("number of frames", numOfFrames)
      frames = []
      # simulate process here
      for car in cars:
        frame = 0 
        for i in range(numOfFrames):
          frame+=1
          car.movement(frame=frame)

          if car.isDeaded:
            break
        frames.append(frame)
      print("Frames", frames)

      cars.sort(key=lambda car: car.fitness, reverse=True)
      print(f"Best fitness: {cars[0].fitness}\n")
      # Evolve the population
      top_cars = cars[:2]  # Keep the top 3 performers
      new_cars = []
      
      print([x.fitness for x in cars])

      #calculate numOfFrames  
      fitness = sum([x.fitness for x in top_cars])/2

      numOfFrames = 300 if (int(fitness+100*2.5) if numOfFrames < fitness+100*2.5  else numOfFrames) < 300 else int(fitness+100*2.5) if numOfFrames < fitness+100*2.5  else numOfFrames

      for _ in range(numCars):
        parent = random.choice(top_cars)
        child = AICar(grid)
        child.copy_from(parent)
        child.mutate()
        new_cars.append(child)
      
      cars = new_cars  # Replace old generation
  except KeyboardInterrupt:
    pass
  finally:
    cars[0].save(saveModelPath)

if __name__ == "__main__":
  playGame(AI = True, modelPath= "model2.pth")
  # trainAI("model2.pth", loadModelPath= "model2.pth")

# what I done:
# added a fitness attribute in AICar
# each AICar now gets its own agent.
# added a mutation method in AICar - this changes the weights of the model by a random amounts and then I can pick the best models in the training loop where the random weights actually helped the model, and keep them. 
# This is similar to bogosort in a way where I'm just trying random numbers each time until something works. 
# i have put main parts into functions to be ready to put it all together in a menu type system.
# created self.rotationMap in Grid class instead of lots of if else statements for efficiency for the track editor feature.
# creayed a menu system with buttons that refresh everytime the screen refreshes. 
# created a basic trainAI screen. 
# the track editor featured fully works
# you can play against the AI that you have trained.
# you can press I to see the workings of the input lines of the AI and the hitboxes.
# the number of frames the AI should be allowed to train with should be variable depending on how long the track is, and how far the ai has made it through the track already. so the number of frames could be estimated to be 
# = currentfitness/bestpossiblefitness * numoftracks*60
# progress * how large the map is (one second per track piece).
# best possible fitness is estimated to be numoftracks * 50 because this is max reward it can have in one lap.
# so numofframes = currentfitness/(numoftracks*50)*numoftracks*60
# = currentfitness*1.2
# if fitness is negative, the num of frames should be 120 to allow AI to get to first piece.