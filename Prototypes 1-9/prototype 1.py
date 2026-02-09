# aims:
# create a window and make a block
# make the block move with a users input

import pygame

# Initialize Pygame
pygame.init()

# Set screen dimensions
screen_width = 800
screen_height = 600
screen = pygame.display.set_mode((screen_width, screen_height))

# Block properties
block_color = (255, 0, 0)  # Red
block_size = 50
block_x = screen_width // 2 - block_size // 2
block_y = screen_height // 2 - block_size // 2
block_speed = 5

# Game loop
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Get pressed keys
    keys = pygame.key.get_pressed()

    # Move the block based on WASD keys
    if keys[pygame.K_w]:
        block_y -= block_speed
    if keys[pygame.K_s]:
        block_y += block_speed
    if keys[pygame.K_a]:
        block_x -= block_speed
    if keys[pygame.K_d]:
        block_x += block_speed

    # Keep block within screen bounds
    block_x = max(0, min(block_x, screen_width - block_size))
    block_y = max(0, min(block_y, screen_height - block_size ))

    # Clear the screen
    screen.fill((0, 0, 0))  # Black

    # Draw the block
    pygame.draw.rect(screen, block_color, (block_x, block_y, block_size, block_size))

    # Update the display
    pygame.display.flip()

# Quit Pygame
pygame.quit()

# what I got done:
# made a game loop where I take a players input and make the block move around the screen
# the block cant go off the edges of the screen