import pickle
from pathlib import Path
import pygame
import neat
from Objects import Snake, Apple, WIDTH, HEIGHT, SQUARE_SIZE
from main import config, get_inputs, aplicar_acao, screen, font, clock


def gravar_video(arquivo_pkl, arquivo_video=None, fps=10,
                 limite_sem_comer=200):
    """Grava em MP4 uma nova partida controlada pelo genoma salvo."""
    try:
        import cv2
        import numpy as np
    except ImportError as erro:
        raise RuntimeError(
            "Instale as dependencias com: python -m pip install opencv-python numpy"
        ) from erro

    if fps <= 0 or limite_sem_comer <= 0:
        raise ValueError("FPS e limites devem ser maiores que zero.")

    pasta_projeto = Path(__file__).resolve().parent
    caminho_pkl = Path(arquivo_pkl)
    if not caminho_pkl.is_absolute():
        caminho_pkl = pasta_projeto / caminho_pkl
    caminho_video = Path(arquivo_video) if arquivo_video else caminho_pkl.with_suffix('.mp4')
    if not caminho_video.is_absolute():
        caminho_video = pasta_projeto / caminho_video

    with open(caminho_pkl, 'rb') as arquivo:
        vencedor = pickle.load(arquivo)
    rede = neat.nn.FeedForwardNetwork.create(vencedor, config)
    snake = Snake()
    apple = Apple()
    tamanho_inicial = snake.length

    codec = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(str(caminho_video), codec, fps, (WIDTH, HEIGHT))
    if not video.isOpened():
        video.release()
        raise RuntimeError(f"Nao foi possivel criar o video: {caminho_video}")

    passos_sem_comer = 0
    movimentos = 0
    motivo = 'encerrado'
    try:
        while True:
            if any(event.type == pygame.QUIT for event in pygame.event.get()):
                motivo = 'janela fechada'
                break
            saidas = rede.activate(get_inputs(snake, apple))
            aplicar_acao(snake, saidas.index(max(saidas)))
            snake.move()
            movimentos += 1
            passos_sem_comer += 1
            colidiu = snake.check_collision()
            if not colidiu and snake.check_eat(apple):
                snake.length += 1
                snake.body.append(snake.body[-1])
                apple.random_position()
                passos_sem_comer = 0

            screen.fill((0, 0, 0))
            for x in range(0, WIDTH, SQUARE_SIZE):
                pygame.draw.line(screen, (50, 50, 50), (x, 0), (x, HEIGHT))
            for y in range(0, HEIGHT, SQUARE_SIZE):
                pygame.draw.line(screen, (50, 50, 50), (0, y), (WIDTH, y))
            snake.draw(screen)
            apple.draw(screen)
            screen.blit(font.render(f'Score: {snake.length - tamanho_inicial}', True, 'white'), (10, 10))
            pygame.display.flip()
            quadro = np.transpose(pygame.surfarray.array3d(screen), (1, 0, 2))
            video.write(cv2.cvtColor(quadro, cv2.COLOR_RGB2BGR))
            clock.tick(fps)

            if colidiu:
                motivo = 'colisao'
                break
            if passos_sem_comer >= limite_sem_comer:
                motivo = 'limite sem comer atingido'
                break
    finally:
        video.release()

    print(f'Video salvo em: {caminho_video}')
    print(f'Macas comidas: {snake.length - tamanho_inicial}')
    print(f'Movimentos: {movimentos}; encerramento: {motivo}')


if __name__ == "__main__":
    gravar_video("winner_50.pkl", "winner_50v2.mp4", fps=30)
    # Para outro genoma, altere a linha acima, por exemplo:
    # gravar_video("winner_50.pkl", "winner_50.mp4", fps=10)



