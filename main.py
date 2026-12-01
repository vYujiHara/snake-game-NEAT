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

class SalvarMelhorPorGeracao(neat.reporting.BaseReporter):
    def __init__(self, geracoes, pasta_saida="."):
        self.geracoes = set(geracoes)
        self.pasta_saida = Path(pasta_saida)
        self.pasta_saida.mkdir(parents=True, exist_ok=True)

        self.geracao_atual = 0
        self.melhor_genoma = None

    def start_generation(self, generation):
        # O NEAT começa a contagem em zero.
        self.geracao_atual = generation + 1

    def post_evaluate(self, config, population, species, best_genome):
        # best_genome é o melhor da geração atual.
        if (
            self.melhor_genoma is None
            or best_genome.fitness > self.melhor_genoma.fitness
        ):
            self.melhor_genoma = best_genome

        # Salva o melhor encontrado até este ponto do treinamento.
        if self.geracao_atual in self.geracoes:
            caminho = self.pasta_saida / f"winner_{self.geracao_atual}.pkl"

            with open(caminho, "wb") as arquivo:
                pickle.dump(self.melhor_genoma, arquivo)

            print(
                f"\nMelhor genoma até a geração "
                f"{self.geracao_atual} salvo em: {caminho}"
            )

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
    # Fitness acumulado durante a partida e atribuido ao genoma no final.
    RECOMPENSA_MACA = 100.0
    RECOMPENSA_APROXIMACAO = 0.2
    # RECOMPENSA_CURVA = 0.02  # Teste
    PENALIDADE_PASSO = 0.05
    PENALIDADE_COLISAO = 20.0
    PENALIDADE_LIMITE = 20.0
    LIMITE_SEM_COMER = 200

    def distancia_manhattan(cabeca, posicao_maca):
        return (abs(cabeca[0] - posicao_maca[0]) +
                abs(cabeca[1] - posicao_maca[1])) / SQUARE_SIZE

    for genome_id, genome in genomes:
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        snake = Snake()
        apple = Apple()
        fitness = 0.0
        passos_sem_comer = 0
        running = True

        while running and passos_sem_comer < LIMITE_SEM_COMER:
            distancia_anterior = distancia_manhattan(snake.head, apple.position)
            output = net.activate(get_inputs(snake, apple))
            decision = output.index(max(output))
            aplicar_acao(snake, decision)
            snake.move()

            '''
            if not snake.check_collision() and decision in (1, 2):
                fitness += RECOMPENSA_CURVA
            '''
            passos_sem_comer += 1
            fitness -= PENALIDADE_PASSO

            if snake.check_collision():
                fitness -= PENALIDADE_COLISAO
                running = False
                continue

            distancia_atual = distancia_manhattan(snake.head, apple.position)
            fitness += RECOMPENSA_APROXIMACAO * (distancia_anterior - distancia_atual)

            if snake.check_eat(apple):
                fitness += RECOMPENSA_MACA
                snake.length += 1
                snake.body.append(snake.body[-1])
                apple.random_position()
                passos_sem_comer = 0

            if VISUALIZE_TRAINING and genome_id > 20000:
                screen.fill((0, 0, 0))
                snake.draw(screen)
                apple.draw(screen)
                screen.blit(font.render(f'Score: {snake.length - 2}', False, "white"), (0, 0))
                screen.blit(font.render(f'Genome #: {genome_id}', False, "white"), (0, 30))
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        sys.exit()
                pygame.display.flip()
                clock.tick(100)

        # Apenas o esgotamento do limite recebe esta penalidade;
        # colisao no ultimo passo nao deve ser penalizada duas vezes.
        if running and passos_sem_comer >= LIMITE_SEM_COMER:
            fitness -= PENALIDADE_LIMITE

        genome.fitness = fitness
        FITNESS_DATA.append(fitness)


def train(generations, filename, analytics = True):
    p = neat.Population(config)
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)
    p.add_reporter(neat.StdOutReporter(True))
    p.add_reporter(
        SalvarMelhorPorGeracao([25, 50, 100])
    )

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
        clock.tick(300)

    print("Replay finished, score:", snake.length - 1)

def contar_nos_ocultos(filename):
    with open(filename, "rb") as arquivo:
        vencedor = pickle.load(arquivo)

    ids_saida = set(config.genome_config.output_keys)

    quantidade = sum(
        1 for id_no in vencedor.nodes
        if id_no not in ids_saida
    )

    print(f"Quantidade de nós ocultos: {quantidade}")




if __name__ == "__main__":
    '''fitness = 100 * maça + 0,5 proximidade da maça - 0,05 passo 
       - 10 colisão - 10 limite de passos atingido 
    '''
    #train(200, "winner_final.pkl")
    #load_play("winner_25.pkl")
    #load_play("winner_50.pkl")
    #load_play("winner_100.pkl")
    #load_play("winner_final.pkl")
    contar_nos_ocultos("winner_25.pkl")
    contar_nos_ocultos("winner_50.pkl")
    contar_nos_ocultos("winner_final.pkl")