import pygame, pickle, sys, neat
from pathlib import Path
from pygame.locals import *
import pandas as pd
from Objects import Snake, Apple
from Objects import WIDTH, HEIGHT, SQUARE_SIZE

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption('Pygame Window')
pygame.init()
font = pygame.font.Font(None, 36)
clock = pygame.time.Clock()

VISUALIZE_TRAINING = False # True -> training much SLOWER!! Set this to False and then load & see the winner file later.
FITNESS_DATA = [] # for analytics purposes


config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                    neat.DefaultSpeciesSet, neat.DefaultStagnation,
                    str(Path(__file__).resolve().parent / "config-feedforward.txt"))

def get_inputs(snake, apple):
    """Perigos imediatos relativos e posicao absoluta da comida."""
    dx, dy = snake.direction
    direcoes = [(dx, dy), (dy, -dx), (-dy, dx)]
    head_x, head_y = snake.head

    def perigo(direcao):
        x = head_x + direcao[0]
        y = head_y + direcao[1]
        # move() retira a cauda antes de verificar colisao.
        return int(x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT
                   or (x, y) in snake.body[:-1])

    apple_x, apple_y = apple.position
    return [
        *(perigo(direcao) for direcao in direcoes),
        int(dy < 0),  # cima
        int(dy > 0),  # baixo
        int(dx < 0),  # esquerda
        int(dx > 0),  # direita
        int(apple_y < head_y),
        int(apple_y > head_y),
        int(apple_x < head_x),
        int(apple_x > head_x),
    ]


def aplicar_acao(snake, acao):
    """0: seguir em frente; 1: virar a esquerda; 2: virar a direita."""
    dx, dy = snake.direction
    if acao == 1:
        snake.direction = (dy, -dx)
    elif acao == 2:
        snake.direction = (-dy, dx)
    elif acao != 0:
        raise ValueError(f"Acao invalida: {acao}")


def eval_genomes(genomes, config):
    for genome_id, genome in genomes:
        net = neat.nn.FeedForwardNetwork.create(genome, config)

        snake = Snake()
        apple = Apple()

        fitness = 0
        steps = 0
        running = True
        

        while running and steps < 1000:
            steps += 1
            # Get inputs for NN
            inputs = get_inputs(snake, apple)

            # Network decision
            output = net.activate(inputs)
            decision = output.index(max(output)) # 0: frente, 1: esquerda, 2: direita
            aplicar_acao(snake, decision)
            
            snake.move()

            # Check apple eating
            if snake.check_eat(apple):
                snake.length += 1
                snake.body.append(snake.body[-1])
                apple.random_position()
                fitness += 100
                steps = 0

            # encourage shorter games
            fitness -= 1

            # Check death
            if snake.check_collision():
                fitness -= 1000
                running = False

            if VISUALIZE_TRAINING and genome_id>20000:
                screen.fill((0, 0, 0))
                snake.draw(screen)
                apple.draw(screen)
                screen.blit(font.render(f'Score: {snake.length}', False, "white"), (0,0))
                screen.blit(font.render(f'Genome #: {genome_id}', False, "white"), (0,30))

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        sys.exit()
                pygame.display.flip()
                clock.tick(100) # fps
            
        genome.fitness = fitness
        FITNESS_DATA.append(fitness)


def train(generations, filename, analytics = True):
    p = neat.Population(config)
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)
    p.add_reporter(neat.StdOutReporter(True))

    winner = p.run(eval_genomes, generations) # generations

    if analytics:
        gen = list(range(len(stats.most_fit_genomes)))
        best = [c.fitness for c in stats.most_fit_genomes]
        avg = stats.get_fitness_mean()
        stdev = stats.get_fitness_stdev()

        df = pd.DataFrame({
            "generation": gen,
            "best_fitness": best,
            "avg_fitness": avg,
            "stdev": stdev
        })

        df.to_csv("fitness_log_11_entradas.csv", index=False)

    # Save winner to file
    with open(filename, "wb") as f:
        pickle.dump(winner, f)

    print(f"Winner saved to {filename}")


def load_play(filename):
    with open(filename, "rb") as f:
        winner = pickle.load(f)

    # Rebuild network from genome
    net = neat.nn.FeedForwardNetwork.create(winner, config)

    snake = Snake()
    apple = Apple()

    running = True
    while running:
        inputs = get_inputs(snake, apple)
        
        output = net.activate(inputs)
        decision = output.index(max(output)) 
        print(output)
        aplicar_acao(snake, decision)
        snake.move()

        if snake.check_eat(apple):
            snake.length += 1
            snake.body.append(snake.body[-1])
            apple.random_position()

        if snake.check_collision():
            running = False

        # draw stuff
        
        screen.fill((0, 0, 0))
        snake.draw(screen)
        apple.draw(screen)
        screen.blit(font.render(f'Score: {snake.length}', False, "white"), (10,0))

        # draw grid (optional)
        for x in range(0, WIDTH, SQUARE_SIZE):
            pygame.draw.line(screen, (50, 50, 50), (x, 0), (x, HEIGHT))
        for y in range(0, HEIGHT, SQUARE_SIZE):
            pygame.draw.line(screen, (50, 50, 50), (0, y), (WIDTH, y))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
        pygame.display.flip()
        clock.tick(200)

    print("Replay finished, score:", snake.length - 1)



# ------------------DO STUFF HERE ----------------

if __name__ == "__main__":
    #train(300, "winner_1.pkl")
    #train(400, "winner_2.pkl")
    load_play("winner_2.pkl")