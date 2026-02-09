#aims: 
# create collision detection between the car and the track.

import math

import pygame
from pygame.surface import SurfaceType

pygame.init()

# screen dimensions
screen_width = 1920
screen_height = 1080
pygame.display.set_caption("   DriverAI")
screen = pygame.display.set_mode((screen_width, screen_height))
# colours
red = (255,0,0)
green = (0,255,0)
blue = (0,0,255)
black = (0,0,0)
white = (255,255,255)

def do_lines_intersect(p1, p2, p3, p4):
  def cross(o, a, b):
      return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

  # Check if segments p1p2 and p3p4 intersect
  return (cross(p1, p3, p4) * cross(p2, p3, p4) < 0) and (cross(p3, p1, p2) * cross(p4, p1, p2) < 0)

def rotate(theta, delta:tuple):
  newDeltaX = delta[0] * math.cos(theta) - delta[1] * math.sin(theta)
  newDeltaY = delta[0] * math.sin(theta) + delta[1] * math.cos(theta)
  return newDeltaX, newDeltaY

def addtuples(tupleOne, tupleTwo) -> tuple:
  result = tuple(map(lambda i, j: i + j, tupleOne, tupleTwo))
  return result

def createDot(center:tuple, draw =False, surface: None | SurfaceType = None, color = red) -> SurfaceType:

  circ = pygame.Surface((10, 10),pygame.SRCALPHA)
  pygame.draw.circle(circ, color=color, center=(5,5), radius = 5, width=100)
  if draw and type(screen) is SurfaceType:
    screen.blit(circ, center)
  return circ

def development_function(block, screen, inGameLoop = False): # use to test stuff so I dont forget to remove code
  pass

def createText(text, x, y):
  font = pygame.font.Font('freesansbold.ttf', 24)
  text = font.render(text, True, white)
  textRect = text.get_rect()
  textRect.center = (x, y)
  return text, textRect

def draw(screen, images: list, player_car, texts, grid):
  for image, position in images:
    screen.blit(image, position)

  grid.draw(screen)

  for i, text in enumerate(texts):
    textProperties = createText(text, screen_width // 10, screen_height // 16 * (i+1))
    screen.blit(textProperties[0], textProperties[1])

  player_car.draw_around_center(screen)

def scale_image(image, factor: float | tuple, resize = False) -> SurfaceType:
  if not resize:
    size = round(image.get_width() * factor), round(image.get_height() * factor)
    return pygame.transform.scale(image, size)
  else:
    return pygame.transform.scale(image, factor)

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

class Block:
  def __init__(self, imagePath, grid):
    self.squareWidth = 100.
    self.width = 0.4 * self.squareWidth
    self.height = self.width *2.5
    # self.x = float(screen_width // 2 - self.width // 2) - (self.width)/2
    # self.y = float(screen_height // 2 - self.height // 2) - (self.height)/2
    self.x = 375.
    self.y = 175.
    self.speed = 0.0
    self.acceleration = -0.02
    self.top_speed = 3.0
    self.pastSpeeds = [0.]*30
    self.isReversing = False
    self.angleDegrees = 0.
    self.angleRadians = 0.
    self.angleAcceleration = 2.
    self.image = scale_image(pygame.image.load(imagePath), (self.squareWidth, self.squareWidth), resize=True)
    self.centre = self.x + 0.5 * self.squareWidth, self.y + 0.5 * self.squareWidth 
    self.cornerDeltas = [(-self.width/2, -self.height/2), # top left - all needs editing
                         (-self.width/2, self.height/2), # bottom left
                         (self.width/2, self.height/2), # bottom right
                         (self.width/2, -self.height/2)] # top right
    self.corners = [addtuples(self.centre, self.cornerDeltas[0]),
                    addtuples(self.centre, self.cornerDeltas[1]),
                    addtuples(self.centre, self.cornerDeltas[2]),
                    addtuples(self.centre, self.cornerDeltas[3])]
    self.lines = [(addtuples(self.corners[0], (5, 5)), addtuples(self.corners[1], (5, 5))), # (x1 y1), (x2 y2)
                  (addtuples(self.corners[1], (5, 5)), addtuples(self.corners[2], (5, 5))),
                  (addtuples(self.corners[2], (5, 5)), addtuples(self.corners[3], (5, 5))),
                  (addtuples(self.corners[3], (5, 5)), addtuples(self.corners[0], (5, 5)))]
    self.grid = grid

  def isInTrack(self):
    return all(self.isCornersInTrack()) and all(self.isLinesInTrack())

  def drawLines(self):
    colourMatch = {
      False : red,
      True: green
    }
    linesInTracks = self.isLinesInTrack()
    colours = [colourMatch[linesInTracks[0]],
               colourMatch[linesInTracks[1]],
               colourMatch[linesInTracks[2]],
               colourMatch[linesInTracks[3]]]
    surface = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA)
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

  def getDots(self, draw = False):
    colours = []
    for boolean in self.isCornersInTrack():
      if boolean:
        colours.append(green)
      else:
        colours.append(red)
    for i in range(len(colours)):
      createDot(self.corners[i], draw= draw, surface = screen, color = colours[i])
    createDot(self.centre, draw= draw, surface = screen, color = blue)

    return self.corners

  def getTracks(self) -> tuple: # returns (track, rowIndex, columnIndex)
    tracks = []
    for corner in self.corners: 
      pieceRowIndex, pieceColumnIndex = grid.getGridPosition(corner)
      piece = grid.grid[pieceRowIndex][pieceColumnIndex]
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

  def isLinesInTrack(self) -> tuple[bool, ...]: # this needs the correct parameters for self.grid.lines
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

  def changeSpeed(self, changeToSpeed):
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
    if all(x == 0 for x in self.pastSpeeds) and changeToSpeed >0:
      self.isReversing = True
    elif round(self.speed,1) == 0.0 and changeToSpeed >0 and not self.isReversing:
      self.speed = 0

  def movement(self, keys):
    moved = False
    self.pastSpeeds.pop(0)
    self.pastSpeeds.append(self.speed)

    # Move the block based on WASD keys
    if keys[pygame.K_w] or keys[pygame.K_UP]:
      self.changeSpeed(self.acceleration)
      moved = True
    elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
      moved = True
      if self.isReversing:
        self.changeSpeed(-self.acceleration*0.75)
      else:
        self.changeSpeed(-self.acceleration*1.5)



    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
      self.changeAngle("left")
    elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
      self.changeAngle("right")

    # slow-down
    if not all(x == 0 for x in self.pastSpeeds[:3]) and not moved:
      if self.isReversing:
        self.changeSpeed(self.acceleration/2)
      else:
        if -self.speed >= (self.top_speed*2/3): # 66%+ speed
          self.changeSpeed(-self.acceleration/2.3)
        elif -self.speed >= (self.top_speed/3): # 33%+ speed
          self.changeSpeed(-self.acceleration/2)
        elif -self.speed < (self.top_speed/3): # less than 33% speed
          self.changeSpeed(-self.acceleration/1.8)

    self.x += math.sin(2*math.pi - self.angleRadians) * self.speed
    self.y += math.cos(2*math.pi - self.angleRadians) * self.speed

    # Keep block within screen bounds
    self.x = max(0, min(self.x, screen_width - self.width))
    self.y = max(0, min(self.y, screen_height - self.height))

    #update stuff here

    self.updateCorners()
    self.updateLines()
    if not self.isInTrack():
      print("You have crashed!") # I need to say that you crashed

  def draw_around_center(self, screen):
    rotated_image = pygame.transform.rotate(self.image, -self.angleDegrees+90)
    new_rect = rotated_image.get_rect(center=self.image.get_rect(topleft=(self.x, self.y)).center)
    screen.blit(rotated_image, new_rect.topleft)

class Grid:
  def __init__(self) -> None:
    self.cellWidth = 120
    self.numRows = 9
    self.numColumns = 16
    # grid[row, column]
    self.grid = [["None" for _ in range(self.numRows)] for _ in range(self.numColumns)]
    self.hasFinishLine = False
    self.finishGridPosition = (None, None)
    self.isFinishLineVertical = None
    self.numOfTracks = 0
    self.tracks = {
    "bendyL&D" : Track("bendyL&D", False, 
      scale_image(pygame.image.load("Images/bendy track L&D.png"),
                  (120, 120) , resize = True)),
    "bendyL&U": Track("bendyL&U", False, 
    scale_image(pygame.image.load("Images/bendy track L&U.png"),
              (120, 120) , resize = True)),
    "bendyR&D": Track("bendyR&D", False, 
     scale_image(pygame.image.load("Images/bendy track R&D.png"),
                 (120, 120) , resize = True)),
    "bendyR&U": Track("bendyR&U", False, 
    scale_image(pygame.image.load("Images/bendy track R&U.png"),
               (120, 120) , resize = True)),
    "finishHorizontal": Track("finishHorizontal", False, 
            scale_image(pygame.image.load("Images/finish line horizontal.png"),
                        (120, 120) , resize = True)),
    "finishVertical": Track("finishVertical", True, 
          scale_image(pygame.image.load("Images/finish line vertical.png"),
                      (120, 120) , resize = True)),
    "straightHorizontal": Track("straightHorizontal", False, 
              scale_image(pygame.image.load("Images/straight track horizontal.png"),
                          (120, 120) , resize = True)),
    "straightVertical": Track("straightVertical", True, 
            scale_image(pygame.image.load("Images/straight track vertical.png"),
                        (120, 120) , resize = True))
    }
    self.linesSurface = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA) # surface of lines
    self.lines = [] #list of lines: ((x1, y1), (x2, y2))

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
    screen.blit(self.linesSurface,(0,0))

  def isValidTrack(self) -> bool:
    if not self.hasFinishLine:
      print("There is no finish line")
      return False
    path = [] # list of gridPositions
    pastDirections = [] # list of UP DOWN...
    path.append(self.finishGridPosition)
    pathIndex = 0
    directions = {
      "UP" : (-1, 0),
      "DOWN":(1, 0),
      "LEFT":(0, -1),
      "RIGHT":(0, 1) }
    numOfTracks = 0
    while True:
      if pathIndex == (self.numColumns * self.numRows) + 1:
        print("I went on too long")
        return False
      rowIndex = path[pathIndex][0]
      columnIndex = path[pathIndex][1]
      track = self.grid[rowIndex][columnIndex]
      if track == "None":
        return False
      numOfTracks += 1
      if pathIndex != 0:
        if "finish" in track.type:
          return numOfTracks == self.numOfTracks
        direction = track.getLeadsTo(pastDirections[pathIndex-1])
      else:
        direction = track.getLeadsTo()
      pastDirections.append(direction)
      if track.isOutOfRange(path[pathIndex], direction):
        print("im out of range")
        return False
      nextGridPos = addGridPositions(path[pathIndex], directions[direction])
      path.append(nextGridPos)
      pathIndex += 1

  def addTrack(self, trackName, coordinates: tuple[int,int], isGridPosition = False) -> bool:
    if trackName == "None":
      return False
    track = self.tracks[trackName]      
    if "finish" in track.type and self.hasFinishLine:
      return False
    if isGridPosition:
      rowIndex, columnIndex = coordinates
    else:
      try:
        rowIndex, columnIndex = self.getGridPosition(coordinates)
      except Exception:
        return False
    if self.grid[rowIndex][columnIndex] != "None":
      return False
    else:
      self.grid[rowIndex][columnIndex] = track
      self.numOfTracks += 1


      surface, linesCoordinates = track.createLines(self.getCoordinates((rowIndex, columnIndex)), self.cellWidth)
      self.linesSurface.blit(surface, (0,0))

      for line in linesCoordinates: # line is ((x1, y1), (x2, y2))
        self.lines.append(line)

      if "finish" in track.type:
        self.hasFinishLine = True
        self.finishGridPosition = rowIndex, columnIndex
        if track.isVertical:
          self.isVerticalFinishLine = True
        else:
          self.isVerticalFinishLine = False
      return True

  def removePiece(self, coordinates) -> bool:
    try:
      rowIndex, columnIndex = self.getGridPosition(coordinates)
    except Exception:
      return False
    if self.grid[rowIndex][columnIndex] == "None":
      return True
    else:
      if self.grid[rowIndex][columnIndex].type == "finish":
        self.hasFinishLine, self.finishGridPosition, self.isFinishLineVertical = False, (None, None), None
      self.grid[rowIndex][columnIndex] = "None"
      self.numOfTracks -= 1
      return True

  def getGridPosition(self, coordinates) -> tuple:
    x, y = coordinates[0], coordinates[1]
    rowIndex = x // self.cellWidth
    columnIndex = y // self.cellWidth
    if rowIndex > self.numRows or columnIndex > self.numColumns:
      raise Exception("The coordinates are not on the screen.")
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

  def createLines(self, coordinates: tuple, trackWidth) -> tuple[SurfaceType, list]:
    surface = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA)
    start_pos, end_pos = coordinates, coordinates
    vectors = [(370*trackWidth/500 - 10, 0), 
               (0, 370*trackWidth/500 - 10)]
    lines = []
    if "Vert" in self.type:
      for i in range(2):
        print(i)
        start_pos = addtuples(coordinates, (trackWidth*i, 1))
        end_pos = addtuples(coordinates, (trackWidth*i, trackWidth-1))
        lines.append((start_pos, end_pos))
        pygame.draw.line(surface, blue, start_pos, end_pos, 2)

    elif "Hori" in self.type:
      for i in range(2):
        start_pos = addtuples(coordinates, (1, trackWidth*i-1))
        end_pos = addtuples(coordinates, (trackWidth-1, trackWidth*i-1))
        lines.append((start_pos, end_pos))
        pygame.draw.line(surface, blue, start_pos, end_pos, 2)

    elif "R&D" in self.type:
      start_pos, end_pos = list(map(addtuples, vectors, (start_pos, end_pos)))
      lines.append((start_pos,end_pos))

    elif "R&U" in self.type:
      start_pos, end_pos = addtuples(coordinates, (0, trackWidth - vectors[0][0])), \
                           addtuples(coordinates, (vectors[0][0], trackWidth))
      lines.append((start_pos,end_pos))

    elif "L&U" in self.type:
      start_pos, end_pos = addtuples(coordinates, (trackWidth, trackWidth- vectors[0][0])), \
                            addtuples(coordinates, (trackWidth - vectors[0][0], trackWidth))
      lines.append((start_pos,end_pos))

    elif "L&D" in self.type:
      start_pos, end_pos = addtuples(coordinates, (trackWidth - vectors[0][0], 0)), \
                            addtuples(coordinates, (trackWidth, vectors[0][0]))
      lines.append((start_pos,end_pos))

    else:
      print("a track was added that isnt any type checked")

    pygame.draw.line(surface, blue, start_pos, end_pos, 2)

    return surface, lines

grid = Grid()
grid.loadGrid()

grass = scale_image(pygame.image.load("Images/grass.png"), 1.3)

player_car = Block("Images/player_car.png", grid)

staticImages = [(grass,(0,0))]

# Game loop
running = True
while running:
  for event in pygame.event.get():
      if event.type == pygame.QUIT:
          running = False

  # Get pressed keys
  keys = pygame.key.get_pressed()
  player_car.movement(keys)

  # Clear the screen
  screen.fill(black) 

  # create text
  texts = [f"Speed {-player_car.speed:.2f}", 
           f"Angle {player_car.angleDegrees:.1f}",
          f"x {player_car.x:.2f}",
          f"y {player_car.y:.2f}",
          #f"is Valid? {grid.isValidTrack()}"
          #f"TLcorner {player_car.topLeftCorner}"
          ]

  # draw stuff here 
  development_function(player_car, screen, inGameLoop=True)
  draw(screen, staticImages, player_car, texts, grid)
  player_car.getDots(draw = True)
  player_car.drawLines()

  print('\033[2J\033[H') # clear the console

  pygame.display.update()
# stop game
grid.saveGrid()
pygame.quit()

# what I done:
# i have created a createDot function that aloows me to mark any point on the screen.
# i have created a method in Block that updates the corners attribute so I can track all four corners of the car. This allows me to then have coordinates I can use for collision detection.
# I have created a method in Block that will detect if all 4 corners are inside of the track. if they are then the dots are coloured green, if not red.
# I have created lines inside the Block class that will detect if they collide with the lines in Track class.
# I have got a way to detect if the car is out of the track or crossing over two tracks where it it not allowed to be.