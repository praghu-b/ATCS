import pygame
import threading
import time
from multiprocessing import Queue

# Pygame settings
WIDTH, HEIGHT = 800, 800
FPS = 30

# Colors
RED = (255, 0, 0)
GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)
GRAY = (50, 50, 50)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
ROAD_COLOR = (100, 100, 100)

def draw_intersection(screen, light_states, vehicle_counts):
    """Draws the intersection and all its components."""
    screen.fill(GRAY)
    
    # Draw roads
    pygame.draw.rect(screen, ROAD_COLOR, (WIDTH/2 - 100, 0, 200, HEIGHT))
    pygame.draw.rect(screen, ROAD_COLOR, (0, HEIGHT/2 - 100, WIDTH, 200))

    # Draw light and count for each lane
    font = pygame.font.Font(None, 36)
    
    lanes = {
        'north': ((WIDTH // 2, 50), (WIDTH // 2, 100)),
        'south': ((WIDTH // 2, HEIGHT - 50), (WIDTH // 2, HEIGHT - 100)),
        'east': ((WIDTH - 50, HEIGHT // 2), (WIDTH - 100, HEIGHT // 2)),
        'west': ((50, HEIGHT // 2), (100, HEIGHT // 2)),
    }

    for lane, pos in lanes.items():
        # Draw light
        pygame.draw.circle(screen, light_states.get(lane, RED), pos[0], 20)
        
        # Draw vehicle count text
        text = font.render(f"{int(vehicle_counts.get(lane, 0))}", True, WHITE)
        text_rect = text.get_rect(center=pos[1])
        screen.blit(text, text_rect)

def run_simulation(queue):
    """Main loop for the Pygame simulation."""
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("ATCS Traffic Simulation")
    
    clock = pygame.time.Clock()
    running = True

    current_states = {'north': RED, 'south': RED, 'east': RED, 'west': RED}
    current_counts = {'north': 0, 'south': 0, 'east': 0, 'west': 0}

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        
        # Check for new data from the controller
        if not queue.empty():
            data = queue.get()
            current_states = data['lights']
            current_counts = data['counts']

        draw_intersection(screen, current_states, current_counts)
        pygame.display.flip()
        clock.tick(FPS)
    
    pygame.quit()