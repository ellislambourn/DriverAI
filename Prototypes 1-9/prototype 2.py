#aims: 
# on this one I am making the block a class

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
    self.width = 50
    self.height = 50
    self.x = screen_width // 2 - self.width // 2
    self.y = screen_height // 2 - self.height // 2
    self.speed = 3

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
        block.y -= block.speed
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        block.y += block.speed
    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
        block.x -= block.speed
    if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        block.x += block.speed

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
# I made it so the arrow keys can also be used for input.
# the block class
# decreased speed of block
# added a width and height for block