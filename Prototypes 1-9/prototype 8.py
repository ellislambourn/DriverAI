#aims: 
# slow-down
# turning


import math

import pygame
from pygame.surface import SurfaceType

pygame.init()

# screen dimensions
screen_width = 1000
screen_height = 1000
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

def draw(screen, images: list, player_car, texts):
  for image, position in images:
    screen.blit(image, position)

  for i, text in enumerate(texts):
    textProperties = createText(text, screen_width // 10, screen_height // 16 * (i+1))
    screen.blit(textProperties[0], textProperties[1])

  player_car.draw_around_center(screen)
  pygame.display.update()

def scale_image(image, factor) -> SurfaceType:
  size = round(image.get_width() * factor), round(image.get_height() * factor)
  return pygame.transform.scale(image, size)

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
    self.angleAcceleration = 1.5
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

grass = scale_image(pygame.image.load("Images/grass.png"), 01.3)
track = scale_image(pygame.image.load("Images/straight track.png"), 0.35)

player_car_png = scale_image(pygame.image.load("Images/player_car.png"), 0.2)
player_car = Block(player_car_png)
images = [(track, (200,200))] # (grass,(0,0)), 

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
          f"y {player_car.y:.2f}"]

  # draw all the images in the list.
  draw(screen, images, player_car, texts)

pygame.quit()

# what I done:
# I have made natural friction while the car is driving. 
# i needed to create a turning coefficient that allows that car to turn fastest when 25% speed, not turn when stationary, and turn slowly at 100% speed. i used a root graph and a cubic for this.