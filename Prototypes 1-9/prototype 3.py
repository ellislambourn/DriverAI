#aims: 
# I want to add basic car physics:
# steering - did not achieve
# moving

import pygame

# Initialize Pygame
pygame.init()

# Set screen dimensions
screen_width = 800
screen_height = 600
screen = pygame.display.set_mode((screen_width, screen_height))

# Block properties
class Block:
  def __init__(self) -> None:
    self.colour = (255, 0, 0)  # Red
    self.width = 25
    self.height = 50
    self.x = float(screen_width // 2 - self.width // 2)
    self.y = float(screen_height // 2 - self.height // 2)
    self.speed = 0.0
    self.acceleration = 0.1
    self.top_speed = -3.0

  def changeSpeed(self, changeToSpeed):
    if self.speed + changeToSpeed > self.top_speed:
      self.speed = self.top_speed
    elif self.speed + changeToSpeed < -1* (self.top_speed):
      self.speed = self.top_speed * -1
    else:
      self.speed += changeToSpeed



block = Block()
# Game loop
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Get pressed keys
    keys = pygame.key.get_pressed()

    # Move the block based on WASD keys
    if keys[pygame.K_w] or keys[pygame.K_UP]:
        block.changeSpeed(block.acceleration)
    elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
        block.changeSpeed(block.acceleration *-1)
    # elif keys[pygame.K_a] or keys[pygame.K_LEFT]:
    #     pass
    # elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
    #     pass

    # updates position
    block.y += block.speed

    # Keep block within screen bounds
    block.x = max(0, min(block.x, screen_width - block.width))
    block.y = max(0, min(block.y, screen_height - block.height ))

    # Clear the screen
    screen.fill((0, 0, 0))  # Black

    # Draw the block
    pygame.draw.rect(screen, block.colour, (block.x, block.y, block.width, block.height))

    # Update the display
    pygame.display.flip()

# Quit Pygame
pygame.quit()

# what I done:
# made it so you cant press more than one key at once
# created an acceleration and a top speed
# created a method that changes the speed of the car so that it never exceeds the top speed.