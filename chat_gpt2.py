"""Interage com um modelo causal instruído baixado localmente."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from tools.registry import executar_ferramentas


def gerar_resposta(
    modelo,
    tokenizer,
    mensagens,
    max_new_tokens,
    temperature,
    top_p,
):
    entradas = tokenizer.apply_chat_template(
        mensagens,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    with torch.no_grad():
        saida = modelo.generate(
            **entradas,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )

    texto_novo = saida[0, entradas["input_ids"].shape[1] :]
    return tokenizer.decode(texto_novo, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description="Chat local com um modelo instruído")
    parser.add_argument(
        "--model-dir",
        default="models/qwen2.5-1.5b-instruct",
        help="Diretório do modelo baixado",
    )
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--system-prompt",
        default=(
            "És o LAMBDA, uma inteligência artificial em desenvolvimento. "
            "Responde em português de forma clara, honesta e útil. "
            "Não inventes detalhes técnicos sobre a tua arquitetura, treino, "
            "memória, ferramentas ou capacidades. Distingue sempre o que está "
            "confirmado do que ainda é desconhecido."
        ),
    )
    parser.add_argument(
        "--adapter-dir",
        default="models/lambda-qwen-1.5b-lora",
        help="Adaptador LoRA persistente; use vazio para desativá-lo",
    )
    parser.add_argument(
        "--knowledge-file",
        default="lambda_finetuning_dataset.jsonl",
        help="Dataset usado pela ferramenta de conhecimento",
    )
    args = parser.parse_args()

    print(f"Carregando modelo de {args.model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    modelo = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        dtype=torch.float32,
    )
    if args.adapter_dir and Path(args.adapter_dir).exists():
        modelo = PeftModel.from_pretrained(modelo, args.adapter_dir, local_files_only=True)
        print(f"Adaptador LoRA carregado de {args.adapter_dir}")
    modelo.eval()
    mensagens = [{"role": "system", "content": args.system_prompt}]
    print("Pronto. Digite 'sair' para encerrar.\n")

    while True:
        try:
            prompt = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAté logo!")
            break

        if prompt.lower() in {"sair", "exit", "quit"}:
            print("Até logo!")
            break
        if not prompt:
            continue

        ferramentas = executar_ferramentas(prompt, args.knowledge_file)
        prompt_para_modelo = prompt
        if ferramentas:
            contexto = "\n\n".join(
                f"[{nome}]\n{resultado}" for nome, resultado in ferramentas
            )
            prompt_para_modelo = (
                f"{prompt}\n\n"
                "Use os resultados das ferramentas abaixo como informação confirmada. "
                "Não inventes uma resposta que contradiga esses resultados.\n"
                f"{contexto}"
            )
            for nome, _ in ferramentas:
                print(f"[Ferramenta usada: {nome}]")

        mensagens.append({"role": "user", "content": prompt_para_modelo})
        resposta = gerar_resposta(
            modelo,
            tokenizer,
            mensagens,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
        )
        mensagens.append({"role": "assistant", "content": resposta})
        print(f"Qwen: {resposta}\n")


if __name__ == "__main__":
    main()
