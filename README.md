# SafeBox EPI — IA

Módulo de visão computacional do SafeBox EPI, desenvolvido para a disciplina de Microcontroladores do IFCE. Usa **YOLO26m v3** para detectar **pessoa, capacete, colete, máscara e óculos de proteção** e devolver suas posições para o software.

## Preparar o ambiente

Use Python 3.12 e execute os comandos na raiz do projeto:

```bash
python3 -m venv local/venv
local/venv/bin/python -m pip install -r requirements.txt
```

Os arquivos do modelo v3 ficam em:

```text
models/safebox-yolo26m-v3/
├── best.pt
└── metadata.json
```

O modelo v3 acompanha o repositório; datasets e arquivos auxiliares locais são ignorados pelo Git. A inferência usa GPU quando disponível e CPU como alternativa.

## Usar no software

```python
import json
from app import analyze_image

resultado = analyze_image("funcionario.jpg")
print(json.dumps(resultado, ensure_ascii=False, indent=2))
```

A função aceita caminho, bytes de imagem ou imagem PIL. Retorna um dicionário pronto para JSON com:

- `model_version`: versão utilizada.
- `image`: largura e altura da imagem.
- `detections`: objetos com classe, nome, confiança e `bbox` (`x1`, `y1`, `x2`, `y2`).

As caixas estão em **pixels da imagem com orientação EXIF aplicada**. Para desenhar, use `(x1, y1)`, largura `x2-x1` e altura `y2-y1`. Escale as coordenadas se redimensionar a imagem. Sem detecções, a lista fica vazia.

## API de inferência

O Docker Compose do `safebox-web` usa este repositório como contexto do serviço `vision`. A imagem usa o modelo v3 em CPU e responde a `GET /health` assim que termina o aquecimento. O `POST /analyze` recebe bytes JPEG e devolve o mesmo JSON de `analyze_image`. O backend adapta `goggles` para a chave de EPI `glasses` e aplica as regras de conformidade.

Para testar o serviço isolado, construa e execute a imagem localmente.

```bash
docker build -t safebox-vision .
docker run --rm -p 127.0.0.1:8001:8000 safebox-vision
```

Em outro terminal, confira a saúde do serviço e envie um JPEG.

```bash
curl --fail http://127.0.0.1:8001/health
curl --fail -H 'Content-Type: image/jpeg' --data-binary @funcionario.jpg http://127.0.0.1:8001/analyze
```

## Demonstração

```bash
local/venv/bin/python -m app.src.demo
```

Permite enviar uma imagem, visualizar as cinco classes marcadas e consultar o JSON completo com objetos, confiança e coordenadas das caixas. Abre em `http://127.0.0.1:7860` e gera um link externo temporário enquanto o processo estiver ativo.
