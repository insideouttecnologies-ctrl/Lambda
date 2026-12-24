"""Busca simples no dataset persistente de conhecimento do LAMBDA."""

import json
import re
import unicodedata
from pathlib import Path


PALAVRAS_IGNORADAS = {
    "a", "as", "ao", "com", "de", "do", "e", "é", "em", "eu", "o", "os",
    "para", "que", "se", "sou", "te", "tu", "um", "uma",
}


def _normalizar(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(caractere for caractere in texto if not unicodedata.combining(caractere))
    return set(re.findall(r"[a-z0-9]+", texto)) - PALAVRAS_IGNORADAS


def buscar(pergunta, caminho="lambda_finetuning_dataset.jsonl", limite=2):
    termos = _normalizar(pergunta)
    if not termos or not Path(caminho).exists():
        return []

    resultados = []
    with Path(caminho).open("r", encoding="utf-8") as arquivo:
        for linha in arquivo:
            registro = json.loads(linha)
            mensagens = registro.get("messages", [])
            pergunta_exemplo = next(
                (item["content"] for item in mensagens if item.get("role") == "user"),
                "",
            )
            resposta_exemplo = next(
                (item["content"] for item in mensagens if item.get("role") == "assistant"),
                "",
            )
            pontuacao = len(termos & _normalizar(pergunta_exemplo))
            if pontuacao:
                resultados.append((pontuacao, pergunta_exemplo, resposta_exemplo))

    resultados.sort(key=lambda item: item[0], reverse=True)
    return [item[1:] for item in resultados[:limite]]
