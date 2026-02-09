#aims: 
# rotate the car around its centre
# add car sprite

import pygame, math

from pygame.surface import SurfaceType

pygame.init()

# screen dimensions
screen_width = 800
screen_height = 600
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

def draw(screen, images: list, player_car):
  for image, position in images:
    screen.blit(image, position)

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
    self.x = float(screen_width // 2 - self.width // 2)
    self.y = float(screen_height // 2 - self.height // 2)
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
    if direction == "left":
      self.angleDegrees += self.angleAcceleration
    elif direction == "right": 
      self.angleDegrees -= self.angleAcceleration
    self.angleRadians = math.radians(self.angleDegrees)

  def changeSpeed(self, changeToSpeed):
    if self.speed + changeToSpeed > self.top_speed:
      self.speed = self.top_speed
    elif self.speed + changeToSpeed < -self.top_speed:
      self.speed = self.top_speed * -1
    else:
      self.speed = round(self.speed+ changeToSpeed, 4)

    # allows the car to stop 
    if self.isReversing and changeToSpeed <0:
      self.isReversing = False
    if all(x == 0 for x in self.pastSpeeds) and changeToSpeed >0:
      self.isReversing = True
    elif round(self.speed,1) == 0.0 and changeToSpeed >0 and not self.isReversing:
      self.speed = 0

  def movement(self, keys):
    self.pastSpeeds.pop(0)
    self.pastSpeeds.append(self.speed)

    # Move the block based on WASD keys
    if keys[pygame.K_w] or keys[pygame.K_UP]:
      self.changeSpeed(self.acceleration)
    elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
      self.changeSpeed(-self.acceleration)

    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
      self.changeAngle("left")
    elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
      self.changeAngle("right")

    self.x += math.sin(self.angleRadians) * self.speed
    self.y += math.cos(self.angleRadians) * self.speed

    # Keep block within screen bounds
    self.x = max(0, min(self.x, screen_width - self.width))
    self.y = max(0, min(self.y, screen_height - self.height))

  def draw_around_center(self, screen):
    rotated_image = pygame.transform.rotate(self.image, self.angleDegrees+90)
    new_rect = rotated_image.get_rect(center=self.image.get_rect(topleft=(self.x, self.y)).center)
    screen.blit(rotated_image, new_rect.topleft)


player_car_png = scale_image(pygame.image.load("player_car.png"), 0.2)
player_car = Block(player_car_png)
images = []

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
          f"x {-player_car.x:.2f}",
          f"y {-player_car.y:.2f}"]
  for i, text in enumerate(texts):
    textProperties = createText(text, screen_width // 10, screen_height // 16 * (i+1))
    screen.blit(textProperties[0], textProperties[1])


  # draw all the images in the list.
  draw(screen, images, player_car)


# Quit Pygame
pygame.quit()

# what I done:
# created a method that makes sure that any change to the angle of the car keeps that angle of the car between 0 and 360 degrees
# added the ability to change the cars angle with user input
# added ability to add as much text as I want to the left side of the screen
# added sprite
# added rotation
# added function that resizes images