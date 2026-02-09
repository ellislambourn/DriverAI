#aims: 
# save grid in a file
# load grid from a file
# fix isValidTrack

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
  pygame.display.update()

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

class Block:
  def __init__(self, carImage):
    self.colour = red
    self.width = 25
    self.height = 50
    self.x = float(screen_width // 2 - self.width // 2) - (self.width)/2
    self.y = float(screen_height // 2 - self.height // 2) - (self.height)/2
    self.speed = 0.0
    self.acceleration = -0.02
    self.top_speed = 3.0
    self.pastSpeeds = [0.]*30
    self.isReversing = False
    self.angleDegrees = 0.
    self.angleRadians = 0.
    self.angleAcceleration = 4.
    self.image = carImage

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
        turningCoefficient = -rootx(percentageSpeed)
      else:
        turningCoefficient = -cubic(percentageSpeed)
    elif percentageSpeed < 0:
      if -percentageSpeed <25:
        turningCoefficient = rootx(-percentageSpeed)
      else:
        turningCoefficient = cubic(-percentageSpeed)
    if direction == "left":
      self.angleDegrees += self.angleAcceleration * turningCoefficient
    elif direction == "right": 
      self.angleDegrees -= self.angleAcceleration * turningCoefficient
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




    self.x += math.sin(self.angleRadians) * self.speed
    self.y += math.cos(self.angleRadians) * self.speed

    # Keep block within screen bounds
    self.x = max(0, min(self.x, screen_width - self.width))
    self.y = max(0, min(self.y, screen_height - self.height))

  def draw_around_center(self, screen):
    rotated_image = pygame.transform.rotate(self.image, self.angleDegrees+90)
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

  def draw(self, screen):
    for rowIndex, row in enumerate(self.grid):
      for columnIndex, track in enumerate(row):
        if type(track) is Track:
          screen.blit(track.image, self.getCoordinates((rowIndex, columnIndex)))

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
    return rowIndex, columnIndex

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
    self.leadsTo : list[str]= []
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

grid = Grid()
grid.loadGrid()

grass = scale_image(pygame.image.load("Images/grass.png"), 1.3)
player_car_png = scale_image(pygame.image.load("Images/player_car.png"), 0.2)

player_car = Block(player_car_png)

images = [(grass,(0,0))]

# Game loop
running = True
while running:
  for event in pygame.event.get():
      if event.type == pygame.QUIT:
          running = False

  # Get pressed keys
  keys = pygame.key.get_pressed()
  player_car.movement(keys)

  # Keep block within screen bounds
  player_car.x = max(0, min(player_car.x, screen_width - player_car.width))
  player_car.y = max(0, min(player_car.y, screen_height - player_car.height))

  # Clear the screen
  screen.fill(black) 

  # create text
  texts = [f"Speed {-player_car.speed:.2f}", 
           f"Angle {player_car.angleDegrees:.1f}",
          f"x {player_car.x:.2f}",
          f"y {player_car.y:.2f}",
          f"is Valid? {grid.isValidTrack()}"]

  draw(screen, images, player_car, texts, grid)

# stop game
grid.saveGrid()
pygame.quit()

# what I done:
# created save method using text file. 
# created load method.
# created a working algorithm that calculates if the user has created a valid track.