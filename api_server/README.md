# LAMBDA Model API

Servidor HTTP sem interface, separado dos scripts de treino e chat. A API usa FastAPI, autenticação Bearer/JWT, MySQL/MariaDB do XAMPP e carrega os modelos locais sob demanda. Cada conversa guarda seu modelo, prompt de sistema e histórico completo de mensagens, incluindo resultados de ferramentas.

O frontend web React/Vite fica em `../lambda-chat-interface/` e usa esta API para login, histórico e geração SSE. Consulte `lambda-chat-interface/README.md` para iniciá-lo.

## Requisitos

- Python 3.10 ou superior.
- XAMPP com MySQL iniciado.
- Pesos base Qwen 2.5 1.5B em `../models/qwen2.5-1.5b-instruct/`.
- Adaptador LoRA em `../models/lambda-qwen-1.5b-lora/`.

## Preparação

1. No phpMyAdmin do XAMPP, crie a base `lambda_ai` com collation `utf8mb4_unicode_ci` (ou execute `CREATE DATABASE lambda_ai CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;`). O usuário configurado precisa de permissão para criar tabelas.
2. Na pasta `api_server`, copie `.env.example` para `.env` e ajuste `DATABASE_URL` para as credenciais do seu MySQL. Exemplo com senha: `mysql+pymysql://root:SENHA@127.0.0.1:3306/lambda_ai?charset=utf8mb4`.
3. Substitua `JWT_SECRET_KEY` por uma chave aleatória forte (pelo menos 32 caracteres; pode gerar com `python -c "import secrets; print(secrets.token_urlsafe(48))"`). O servidor recusa iniciar com o valor de exemplo ou uma chave curta.
4. Instale as dependências de `api_server/requirements.txt` no ambiente Python escolhido.
5. A partir da raiz do repositório, inicie o servidor com `python -m uvicorn app.main:app --app-dir api_server --host 127.0.0.1 --port 8000`. Também é possível executar diretamente `python api_server/app/main.py`.

Na primeira inicialização, as tabelas `users`, `chats` e `messages` são criadas automaticamente. A API Swagger fica em `http://127.0.0.1:8000/docs`; a referência OpenAPI está em `/openapi.json`.

## Endpoints principais

- `POST /auth/register`: cria uma conta (e-mail e senha com no mínimo 8 caracteres).
- `POST /auth/token`: login OAuth2; envie `username` com o e-mail e `password` como formulário. Retorna JWT Bearer.
- `GET /auth/me`: perfil autenticado.
- `GET /models`: lista perfis de modelos e informa se os pesos locais estão disponíveis.
- `GET /tools`: lista ferramentas instaladas.
- `POST /chats`: cria conversa com `model_id` opcional e `system_prompt` opcional.
- `GET /chats` e `GET /chats/{id}`: lista conversas do usuário e recupera uma conversa com todas as mensagens.
- `PATCH /chats/{id}`: altera título, prompt de sistema ou modelo usado nas próximas mensagens.
- `DELETE /chats/{id}`: remove conversa e mensagens relacionadas.
- `DELETE /chats`: remove todas as conversas do usuário autenticado.
- `PATCH /chats/{id}/messages/{message_id}/rating`: salva avaliação `up`, `down` ou `null` de uma resposta.
- `POST /chats/{id}/messages`: recebe texto, configurações de geração e ferramentas opcionais; retorna as mensagens persistidas nessa interação.
- `POST /chats/{id}/messages/stream`: mesmo envio com resposta progressiva via Server-Sent Events (`messages`, `token`, `done` ou `error`); salva a resposta completa ao terminar.

Todos os endpoints, exceto `/health`, `/auth/register`, `/auth/token`, `/models` e `/tools`, requerem `Authorization: Bearer <token>`. Os dados de cada usuário ficam isolados por proprietário.

### Escolha do modelo

O único perfil servido é `qwen2.5-1.5b-lambda`: Qwen 2.5 1.5B com `models/lambda-qwen-1.5b-lora`. A inferência é local e os arquivos não são baixados automaticamente. O perfil aparece com `available: false` caso os pesos base ou o adaptador não estejam instalados.

### Adição de ferramentas

Adicione um arquivo Python confiável em `app/tool_plugins/` e registre a função com `register_tool` importado de `app.services.tools`. Exemplo mínimo:

```python
from app.services.tools import register_tool


@register_tool("eco", "Repete o texto recebido.", lambda text: text.startswith("repete:"))
def eco(text: str) -> str:
	return text.removeprefix("repete:").strip()
```

Cada ferramenta declara nome, descrição, predicado `should_run(texto)` e uma função que recebe o texto e retorna resultado textual ou `None`. Reinicie a API após instalar o plugin. O endpoint de envio pode escolher ferramentas com `tools: ["nome"]`; omitindo o campo, todas as ferramentas registradas podem ser executadas. Ferramentas são código executável do servidor: instale apenas plugins revisados e confiáveis.

As ferramentas existentes `calculadora` e `conhecimento` são integradas automaticamente. Resultados são armazenados como mensagens com `role: "tool"` e incluídos no contexto da inferência.

## Configurações

Veja `api_server/.env.example`. `DEFAULT_MODEL` define o modelo padrão; `MAX_NEW_TOKENS`, `MAX_CONTEXT_TOKENS` e `MAX_MESSAGE_CHARS` limitam geração, contexto e tamanho de mensagem. `CORS_ORIGINS` aceita origens separadas por vírgula. A API não habilita CORS por padrão.

O carregamento dos pesos é tardio: o primeiro pedido para cada perfil pode levar alguns minutos e ocupar memória significativa. Para limitar o uso de RAM/VRAM, apenas um perfil fica carregado por vez; trocar de modelo descarrega o anterior e as inferências são serializadas entre os perfis.
