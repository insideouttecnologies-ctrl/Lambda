"""Registro e execução das ferramentas locais do LAMBDA."""

from .calculator import tentar_calcular
from .knowledge import buscar


def executar_ferramentas(pergunta, knowledge_file):
    resultados = []

    calculo = tentar_calcular(pergunta)
    if calculo is not None:
        resultados.append(("calculadora", f"Resultado exato: {calculo}"))

    encontrados = buscar(pergunta, knowledge_file)
    if encontrados:
        contexto = "\n".join(
            f"Pergunta relacionada: {pergunta_exemplo}\nResposta confirmada: {resposta}"
            for pergunta_exemplo, resposta in encontrados
        )
        resultados.append(("conhecimento", contexto))

    return resultados
