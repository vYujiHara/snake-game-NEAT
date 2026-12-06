import os

import pandas as pd
import matplotlib.pyplot as plt


def gerar_grafico(nome_csv):
    pasta_script = os.path.dirname(os.path.abspath(__file__))

    # Procura o CSV nessa mesma pasta
    caminho_csv = os.path.join(pasta_script, nome_csv)

    dados = pd.read_csv(caminho_csv)

    plt.figure(figsize=(12, 6))

    plt.plot(
        dados["generation"],
        dados["best_fitness"],
        label="Best fitness",
        color="green"
    )

    plt.plot(
        dados["generation"],
        dados["avg_fitness"],
        label="Average fitness",
        color="blue"
    )

    plt.title("Fitness ao longo das gerações")
    plt.xlabel("Geração")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    caminho_grafico = os.path.join(
        pasta_script,
        "grafico_fitness.png"
    )

    plt.savefig(caminho_grafico, dpi=300)
    print("Gráfico salvo:", caminho_grafico)

    plt.show()


if __name__ == "__main__":
    gerar_grafico("fitness_log_11_entradas.csv")