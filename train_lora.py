"""Treina um adaptador LoRA persistente para o Qwen usando conversas JSON/JSONL."""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


class ConversasDataset(Dataset):
    def __init__(self, caminho, tokenizer, max_seq_length=512):
        self.exemplos = []
        texto = Path(caminho).read_text(encoding="utf-8")
        dados = json.loads(texto)
        registros = dados if isinstance(dados, list) else [dados]
        for registro in registros:
            if not isinstance(registro, dict) or not isinstance(registro.get("messages"), list):
                raise ValueError("Cada exemplo precisa conter uma lista 'messages'.")
            tokenizado = tokenizer.apply_chat_template(
                registro["messages"],
                tokenize=True,
                add_generation_prompt=False,
            )
            ids = tokenizado["input_ids"] if "input_ids" in tokenizado else tokenizado
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            ids = ids[:max_seq_length]
            self.exemplos.append({"input_ids": ids, "attention_mask": [1] * len(ids)})

    def __len__(self):
        return len(self.exemplos)

    def __getitem__(self, indice):
        return self.exemplos[indice]


def main():
    parser = argparse.ArgumentParser(description="Fine-tuning LoRA do Qwen")
    parser.add_argument("--base-model-dir", default="models/qwen2.5-1.5b-instruct")
    parser.add_argument("--allow-download", action="store_true", help="Permite baixar o modelo do Hugging Face.")
    parser.add_argument("--dataset", default="lambda_dataset.json")
    parser.add_argument("--output-dir", default="models/lambda-qwen-1.5b-lora")
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--max-seq-length", type=int, default=512)
    args = parser.parse_args()

    print(f"Carregando modelo base de {args.base_model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model_dir, local_files_only=not args.allow_download
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    modelo = AutoModelForCausalLM.from_pretrained(
        args.base_model_dir,
        local_files_only=not args.allow_download,
        dtype=torch.float32,
    )
    modelo.config.use_cache = False
    modelo.gradient_checkpointing_enable()
    modelo = get_peft_model(
        modelo,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    modelo.print_trainable_parameters()

    dataset = ConversasDataset(args.dataset, tokenizer, args.max_seq_length)
    if not dataset:
        raise ValueError("O dataset está vazio.")

    treino = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        remove_unused_columns=False,
    )
    treinador = Trainer(
        model=modelo,
        args=treino,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print(f"Treinando {len(dataset)} exemplos...")
    treinador.train()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    modelo.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Adaptador LoRA salvo em {args.output_dir}")


if __name__ == "__main__":
    main()
