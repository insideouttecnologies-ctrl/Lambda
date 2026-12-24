"""Calculadora segura para expressões aritméticas simples."""

import ast
import operator
import re


OPERADORES = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calcular(expressao):
    """Avalia apenas números, parênteses e operadores aritméticos."""
    arvore = ast.parse(expressao, mode="eval")

    def avaliar(no):
        if isinstance(no, ast.Expression):
            return avaliar(no.body)
        if isinstance(no, ast.Constant) and isinstance(no.value, (int, float)):
            return no.value
        if isinstance(no, ast.BinOp) and type(no.op) in OPERADORES:
            esquerda = avaliar(no.left)
            direita = avaliar(no.right)
            if isinstance(no.op, ast.Pow) and abs(direita) > 100:
                raise ValueError("expoente demasiado grande")
            return OPERADORES[type(no.op)](esquerda, direita)
        if isinstance(no, ast.UnaryOp) and type(no.op) in OPERADORES:
            return OPERADORES[type(no.op)](avaliar(no.operand))
        raise ValueError("expressão não suportada")

    resultado = avaliar(arvore)
    if isinstance(resultado, float) and resultado.is_integer():
        return str(int(resultado))
    return str(resultado)


def tentar_calcular(pergunta):
    """Retorna um resultado quando a pergunta contém uma expressão válida."""
    candidata = pergunta.lower()
    candidata = re.sub(r"^(quanto é|calcula|calcule|resolve|qual é o resultado de)\s*", "", candidata)
    candidata = candidata.rstrip("?.!")
    if not re.fullmatch(r"[0-9+\-*/%().\s^]+", candidata):
        encontrado = re.search(r"[0-9][0-9+\-*/%().\s^]*", candidata)
        if not encontrado:
            return None
        candidata = encontrado.group(0).strip()
    candidata = candidata.replace("^", "**")
    try:
        return calcular(candidata)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None
