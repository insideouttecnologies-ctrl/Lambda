# Ferramentas do LAMBDA

As ferramentas deste diretório são módulos Python locais e offline.

- `calculator.py`: calcula expressões aritméticas sem executar código arbitrário.
- `knowledge.py`: procura respostas relacionadas no `lambda_finetuning_dataset.jsonl`.
- `registry.py`: registra e executa as ferramentas antes da geração do modelo.

Para adicionar uma ferramenta, crie um módulo e registre sua chamada em `registry.py`.
