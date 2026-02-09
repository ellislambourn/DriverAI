import pygame
from main import *
import matplotlib.pyplot as plt
from collections import deque
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
# Initialize pygame
pygame.init()

# Screen setup
SCREEN_WIDTH, SCREEN_HEIGHT = 1278, 720
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Game Menu")

# Colors
WHITE = (255, 255, 255)
GREY = (100, 100, 100)
BLACK = (0, 0, 0)
BLUE = (0, 100, 255)
ORANGE = (254, 83,23)
GREEN = (0, 200, 100)
YELLOW = (253, 167, 46)
RED = (255, 0, 0)

# Fonts
font = pygame.font.Font(None, 40)
game_logo = pygame.image.load("Images/DriverAI logo.png")
cursor_img = pygame.transform.scale(pygame.image.load("Images/DriverAI cursor.png"), (21,32))

# pygame.mouse.set_visible(False)

# Game states
buttonPressed = "menu"  # Start in the menu

def make_graph(generations, fitness_scores): # stolen from gpt
    fig, ax = plt.subplots()
    ax.plot(generations, fitness_scores, label='Best Fitness', color='blue')
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness")
    ax.set_title("Fitness Progression")
    ax.legend()
    canvas = FigureCanvas(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    raw_data = renderer.tostring_rgb()
    size = canvas.get_width_height()
    plt.close(fig)
    return pygame.image.fromstring(raw_data, size, "RGB")

def draw_button(text, x, y, w, h, color, action=None):
    """Draws a button and returns whether it was clicked."""
    global buttonPressed
    mouse = pygame.mouse.get_pos()
    click = pygame.mouse.get_pressed()

    # Change color on hover
    if x < mouse[0] < x + w and y < mouse[1] < y + h:
        pygame.draw.rect(screen, (color[0]*0.8, color[1]*0.8, color[2]*0.8), (x, y, w, h))
        if click[0] and action:
            buttonPressed = action
            time.sleep(0.3)  # Prevents double clicking

    else:
        pygame.draw.rect(screen, color, (x, y, w, h))

    # Draw text
    text_surf = font.render(text, True, WHITE)
    text_rect = text_surf.get_rect(center=(x + w // 2, y + h // 2))
    screen.blit(text_surf, text_rect)

def showPopup(screen, message: str):
    """Displays a popup box with a message."""
    popup_width, popup_height = 400, 150
    popup_x = SCREEN_WIDTH // 2 - popup_width // 2
    popup_y = SCREEN_HEIGHT // 2 - popup_height // 2

    font = pygame.font.Font(None, 36)
    message_surface = font.render(message, True, BLACK)

    popup_running = True
    while popup_running:
        screen.fill(GREY, (popup_x, popup_y, popup_width, popup_height))  # Draw box
        pygame.draw.rect(screen, BLACK, (popup_x, popup_y, popup_width, popup_height), 3)  # Border
        screen.blit(message_surface, (popup_x + 50, popup_y + 40))

        # Draw "OK" button
        draw_button("OK", popup_x + 150, popup_y + 80, 100, 40, RED, "ok_popup")

        pygame.display.update()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
            keys = pygame.key.get_pressed()
            if keys[pygame.K_ESCAPE]:
                popup_running = False
            if buttonPressed == "ok_popup":
                popup_running = False

def menu_screen():
    """Main menu UI"""
    screen.fill(BLACK)
    screen.blit(game_logo, (SCREEN_WIDTH // 2 - 250, 50))
    draw_button("Play Game", SCREEN_WIDTH // 2 - 140, 200, 200, 50, BLUE, "play game1")
    draw_button("Train AI", SCREEN_WIDTH // 2 - 140, 300, 200, 50, YELLOW, "train ai1")
    draw_button("Make Track", SCREEN_WIDTH // 2 - 140, 400, 200, 50, GREEN, "edit track")
    draw_button("Quit", SCREEN_WIDTH // 2 - 140, 500, 200, 50, RED, "quit")

def pickMode(screen):
  screen.fill(BLACK)
  screen.blit(game_logo, (SCREEN_WIDTH // 2 - 250, 50))
  draw_button("Manual", SCREEN_WIDTH // 2 - 140, 200, 200, 50, BLUE, "play game2 manual")
  draw_button("Play with AI 1", SCREEN_WIDTH // 2 - 140, 300, 200, 50, YELLOW, "play game2 ai1")
  draw_button("Play with AI 2", SCREEN_WIDTH // 2 - 140, 400, 200, 50, GREEN, "play game2 ai2")
  draw_button("AI Showdown", SCREEN_WIDTH // 2 - 140, 500, 200, 50, ORANGE, "play game2 AIshowdown")
  draw_button("Back", SCREEN_WIDTH // 2 - 140, 600, 200, 50, RED, "menu")

def pickAI(screen):
    screen.fill(BLACK)
    screen.blit(game_logo, (SCREEN_WIDTH // 2 - 250, 50))
    draw_button("New", SCREEN_WIDTH // 2 - 140, 200, 200, 50, BLUE, "train ai2 new")
    draw_button("Train AI 1", SCREEN_WIDTH // 2 - 140, 300, 200, 50, YELLOW, "train ai2 model1")
    draw_button("Train AI 2", SCREEN_WIDTH // 2 - 140, 400, 200, 50, GREEN, "train ai2 model2")
    draw_button("Back", SCREEN_WIDTH // 2 - 140, 500, 200, 50, RED, "menu")

def overrideAI(screen):
    screen.fill(BLACK)
    screen.blit(game_logo, (SCREEN_WIDTH // 2 - 250, 50))
    draw_button("Reset AI 1", SCREEN_WIDTH // 2 - 140, 200, 200, 50, BLUE, "train ai2 override1")
    draw_button("Reset AI 2", SCREEN_WIDTH // 2 - 140, 300, 200, 50, YELLOW, "train ai2 override2")
    draw_button("Back", SCREEN_WIDTH // 2 - 140, 400, 200, 50, RED, "train ai1")

def editTrack(screen):
    grid = Grid(1178) # leaves space at the side.
    grid.loadGrid()
    screen.fill(BLACK)
    pygame.draw.rect(screen, GREY, (0, SCREEN_HEIGHT - 56, SCREEN_WIDTH, 56))
    pygame.draw.rect(screen, GREY, (SCREEN_WIDTH - 100, 0, 100, SCREEN_HEIGHT))
    screen.blit(pygame.transform.scale(game_logo, (140,50)), (10, SCREEN_HEIGHT - 55))
    font = pygame.font.Font(None, 30)
    texts = ["Current:", "Back: Esc", "Straight:", "S", "Corner: C", "Finish: F", "Rotate: R", "Delete: Right Click OR D", "Place: Left Click", "Nothing:", "Space", "Reset: Del"]
    positions = [(SCREEN_WIDTH - 90, 10), (200, SCREEN_HEIGHT - 40), (SCREEN_WIDTH - 90, 270), (SCREEN_WIDTH - 60, 295), (SCREEN_WIDTH - 95, 340), (SCREEN_WIDTH - 95, 380), (350, SCREEN_HEIGHT - 40), (750, SCREEN_HEIGHT - 40), (500, SCREEN_HEIGHT - 40), (SCREEN_WIDTH - 90, 420), (SCREEN_WIDTH - 80, 445), (1050, SCREEN_HEIGHT - 40)]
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
    currentTrack : str = "None" 
    editTrackRunning = True
    while editTrackRunning:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                editTrackRunning = False
        editTrackKeys = pygame.key.get_pressed()
        editTrackMouse = pygame.mouse.get_pressed()
        editTrackMouse_pos = pygame.mouse.get_pos()
        

        if editTrackKeys[pygame.K_ESCAPE]:
            time.sleep(0.2)
            editTrackRunning = False

        if editTrackKeys[pygame.K_r]:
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

        if editTrackMouse[0] and currentTrack != "None" and currentTrack != "delete":
            action = True
            grid.addTrack(currentTrack, editTrackMouse_pos)
        elif (editTrackMouse[2] and currentTrack == "None") or (currentTrack == "delete" and editTrackMouse[0]):
            action = True
            grid.removeTrack(editTrackMouse_pos)
        if editTrackMouse_pos[0] > SCREEN_WIDTH - 90 and editTrackMouse_pos[1] > SCREEN_HEIGHT - 130:
            action = True

        if action:
            action = False
            screen.fill(BLACK)
            pygame.draw.rect(screen, GREY, (0, SCREEN_HEIGHT - 56, SCREEN_WIDTH, 56))
            pygame.draw.rect(screen, GREY, (SCREEN_WIDTH - 100, 0, 100, SCREEN_HEIGHT))
            screen.blit(pygame.transform.scale(game_logo, (130,50)), (10, SCREEN_HEIGHT - 55))
            screen.blits(surfaces_and_rects)
            if currentTrack != "None" and currentTrack != "delete":
                image = grid.tracks.get(currentTrack).image
                image_rect = image.get_rect(midtop=(SCREEN_WIDTH - 50, 50))
                screen.blit(image, image_rect)

            grid.draw(screen)
            draw_button("Save", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 130, 80, 50, GREEN, "save track")
            draw_button("Back", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 60, 80, 50, RED, "menu")
            pygame.display.update()

        if buttonPressed == "menu":  # Exit track editor when "Back" is pressed
            editTrackRunning = False
        elif buttonPressed == "save track":
            isValidTrack, errorMessage = grid.isValidTrack()
            if isValidTrack:
                grid.saveGrid()
                editTrackRunning = False
            else:
                showPopup(screen, errorMessage)
                action = True

def train(screen, saveModelPath : str, loadModelPath : str | None = None):
    grid = Grid(SCREEN_WIDTH)
    grid.loadGrid()
    generations = []
    fitness_scores = []
    time_records = []

    #########################
    numCars = 10
    cars = [AICar(grid) for _ in range(numCars)]
    running = True
    generation = 0
    for car in cars:
        if loadModelPath:
            car.load(loadModelPath)
        car.agent.train()

    numOfFrames = 300
    while running:
        start_time = time.time()
        generation += 1
        for car in cars:
            car.fitness = 0
        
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

        cars.sort(key=lambda car: car.fitness, reverse=True)
        generations.append(generation)
        fitness_scores.append(cars[0].fitness)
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

        fitness = sum([x.fitness for x in top_cars])/3 
        numOfFrames = 300 if (int(fitness+100*2.5) if numOfFrames < fitness+100*2.5  else numOfFrames) < 300 else int(fitness+100*2.5) if numOfFrames < fitness+100*2.5  else numOfFrames

#############################
        end_time = time.time()
        time_records.append(end_time - start_time)
        avg_time = sum(time_records) / len(time_records)
        
        screen.fill(BLACK)
        # graph_surface = draw_graph()
        # screen.blit(graph_surface, (100, 100))
        gen_text = font.render(f"Generation: {generation}", True, WHITE)
        time_text = font.render(f"Avg Time/Gen: {avg_time:.2f}s", True, WHITE)
        fitness_text = font.render(f"Current Score: {top_cars[0].fitness}", True, WHITE)
        press_space_text = font.render(f"Press Space to watch generation {top_cars[0].fitness}", True, WHITE)
        screen.blit(gen_text, (20, 20))
        screen.blit(time_text, (20, 50))
        screen.blit(fitness_text, (20, 80))
        draw_button("Save", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 130, 80, 50, GREEN, "save model")
        draw_button("Back", SCREEN_WIDTH - 90, SCREEN_HEIGHT - 60, 80, 50, RED, "back")
        pygame.display.update()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
              running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
              running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
              playGame(AI = True, generation = old_cars)

        if buttonPressed == "save model":
            cars[0].save(saveModelPath)
            running = False
            break
        elif buttonPressed == "back":
            running = False
            break

# Main loop
running = True
while running:
    screen.fill(BLACK)
    screen.blit(game_logo, (SCREEN_WIDTH // 2 - 200, SCREEN_HEIGHT // 2 - 100))
    font = pygame.font.Font(None, 25)
    screen.blit(font.render("Press ESC if stuck", True, WHITE), (font.render("Press ESC if stuck", True, WHITE)).get_rect(midtop=(SCREEN_WIDTH // 2, SCREEN_HEIGHT - 75)))
    font = pygame.font.Font(None, 40)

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

    # print("Current screen: ", buttonPressed)

    # Manage screen states
    if buttonPressed == "menu":
        menu_screen()

    elif buttonPressed == "play game1":
        pickMode(screen)

    elif "play game2" in buttonPressed:
        if "manual" in buttonPressed:
            playGame()
            buttonPressed = "play game1"
        elif "ai1" in buttonPressed:
            playGame(AI = True, modelPath = "model1.pth")
            buttonPressed = "play game1"
        elif "ai2" in buttonPressed:
            playGame(AI = True, modelPath = "model2.pth")
            buttonPressed = "play game1"
        elif "AIshowdown" in buttonPressed:
            playGame(AI=True, modelPath = "model1.pth", extraModelPath = "model2.pth")

    elif buttonPressed == "train ai1":
        pickAI(screen)
    
    elif "train ai2" in buttonPressed:
        if "new" in buttonPressed:
            overrideAI(screen)
        elif "override1" in buttonPressed:
            print("got here")
            train(screen, saveModelPath = "model1.pth")
            buttonPressed = "train ai1"
        elif "override2" in buttonPressed:
            train(screen, saveModelPath = "model2.pth")
            buttonPressed = "train ai1"
        elif "model1" in buttonPressed:
            train(screen, saveModelPath = "model1.pth", loadModelPath= "model1.pth")
            buttonPressed = "train ai1"
        elif "model2" in buttonPressed:
            train(screen, saveModelPath = "model2.pth", loadModelPath= "model2.pth")
            buttonPressed = "train ai1"
        
    elif buttonPressed == "edit track":
        editTrack(screen)
        buttonPressed = "menu"
        
    elif buttonPressed == "quit":
        running = False

    pygame.display.update()

pygame.quit()