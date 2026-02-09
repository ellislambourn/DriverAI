#aims: 
# rotate the car around its centre

import pygame

# Initialize Pygame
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

# text
def createText(text, x, y):
  font = pygame.font.Font('freesansbold.ttf', 24)
  text = font.render(text, True, white)
  textRect = text.get_rect()
  textRect.center = (x, y)
  return text, textRect

class Block:
  def __init__(self) -> None:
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
    self.angle = 0.
    self.angleAcceleration = 1.5

  def changeAngle(self, direction: str):
    if self.angle + self.angleAcceleration < 0.:
      self.angle += 360.
    elif self.angle + self.angleAcceleration > 360.:
      self.angle -= 360.
    if direction == "left":
      self.angle -= self.angleAcceleration
    elif direction == "right": 
      self.angle += self.angleAcceleration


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

block = Block()

# Game loop
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False


    # Get pressed keys
    keys = pygame.key.get_pressed()
    block.pastSpeeds.pop(0)
    block.pastSpeeds.append(block.speed)
    # Move the block based on WASD keys
    if keys[pygame.K_w] or keys[pygame.K_UP]:
        block.changeSpeed(block.acceleration)
    elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
        block.changeSpeed(-block.acceleration)
    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
        block.changeAngle("left")
    elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        block.changeAngle("right")

    # updates position
    block.y += block.speed

    # Keep block within screen bounds
    block.x = max(0, min(block.x, screen_width - block.width))
    block.y = max(0, min(block.y, screen_height - block.height ))

    # Clear the screen
    screen.fill(black) 

    # create text
    texts = [f"Speed {-block.speed:.2f}", 
             f"Angle {block.angle:.1f}"]
    for i, text in enumerate(texts):
      textProperties = createText(text, screen_width // 10, screen_height // 16 * (i+1))
      screen.blit(textProperties[0], textProperties[1])


    # Draw the block
    pygame.draw.rect(screen, block.colour, (block.x, block.y, block.width, block.height))
    # Update the display
    pygame.display.flip()

# Quit Pygame
pygame.quit()

# what I done:
# created a method that makes sure that any change to the angle of the car keeps that angle of the car between 0 and 360 degrees
# added the ability to change the cars angle with user input
# added ability to add as much text as I want to the left side of the screen