# Luxray Vision
Corretor automático de folhas de respostas via câmera.

Aponta a câmera para a folha, aperta SPACE e o sistema detecta as respostas marcadas, compara com o gabarito e exibe o resultado na tela.

---

## Requisitos

- Python 3.10+
- Webcam (notebook, USB ou celular via **Iriun Webcam**)

---

## Instalação

```bash
# 1. Clone ou baixe o projeto
cd Alakazam

# 2. Crie e ative o ambiente virtual (recomendado)
python -m venv .venv
source .venv/bin/activate        # Linux / Mac
.venv\Scripts\activate           # Windows

# 3. Instale as dependências
pip install -r requirements.txt
```

---

## Configurar o Gabarito

Abra `data/gabarito.json` e preencha cada questão com `A`, `B`, `C` ou `D`:

```json
{
  "1": "A",
  "2": "C",
  "3": "B",
  "4": "D",
  "5": "A"
}
```

- Questões com valor `null` são ignoradas na correção
- O arquivo suporta até 200 questões (1 a 200)
- Salve o arquivo antes de rodar

---

## Rodando

### Webcam do notebook (padrão)
```bash
python main.py
```

### Celular via Iriun Webcam
```bash
python main.py --camera 1
```
Se der erro de câmera, o sistema tenta automaticamente os índices 0 a 9 e usa o primeiro que funcionar.

### Arquivo de imagem
```bash
python main.py --image foto_da_folha.jpg
```

### Layout da folha

| Layout | Questões | Uso |
|--------|----------|-----|
| `reading` | Q101–200, duas colunas | padrão |
| `listening` | Q1–100, duas colunas | `--layout listening` |
| `simple` | Q1–10, uma coluna | `--layout simple` |

```bash
python main.py --layout listening
python main.py --image folha.jpg --layout reading
```

### Gabarito alternativo
```bash
python main.py --gabarito data/gabarito_turma2.json
```

### Salvar resultado
```bash
python main.py --save data/results/aluno.json
python main.py --save data/results/aluno.csv
```

---

## Controles na janela

| Tecla | Ação |
|-------|------|
| `SPACE` | Captura o frame atual e corrige |
| `S` | Salva o último resultado |
| `R` | Limpa o resultado, volta ao feed ao vivo |
| `Q` / `ESC` | Fecha o programa |

---

## Fluxo de uso

```
1. Preencha data/gabarito.json com as respostas corretas
2. Rode: python main.py
3. Aponte a câmera para a folha do aluno
4. Aguarde a mensagem "Folha detectada" (contorno verde)
5. Aperte SPACE
6. Veja o resultado:
     Verde  = acertou
     Vermelho = errou
     Painel inferior: score, acertos, erros
7. Aperte S para salvar, R para corrigir o próximo aluno
```

---

## Usando o Iriun Webcam (câmera do celular)

O Iriun cria uma câmera virtual que o OpenCV reconhece normalmente.

**Passos:**
1. Instale o app **Iriun Webcam** no celular (Android/iOS)
2. Instale o driver do PC em [iriun.com](https://iriun.com)
3. Conecte celular e PC na **mesma rede Wi-Fi** (ou cabo USB)
4. Abra o app no celular e o driver no PC (fica na bandeja do sistema)
5. Rode `python main.py --camera 1`

**Descobrir o índice correto da câmera:**
```bash
python -c "
import cv2, sys
backend = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY
for i in range(5):
    cap = cv2.VideoCapture(i, backend)
    if cap.isOpened():
        ret, f = cap.read()
        print(f'Index {i}: OK {f.shape if ret else \"sem frame\"}')
        cap.release()
    else:
        print(f'Index {i}: nao encontrado')
"
```

> **Dica:** com o celular você consegue posicionar a câmera diretamente acima da folha, o que melhora muito a detecção.

---

## Calibração da grade (modo debug)

Se o sistema não estiver detectando as respostas corretamente, rode com `--debug` para ver a grade sobreposta na folha:

```bash
python main.py --image folha.jpg --debug
```

Uma grade **ciano** aparece sobre as células. Se não estiver alinhada, edite os valores de `x_start`, `x_end`, `y_start`, `y_end` em `src/config.py`:

```python
def layout_reading() -> List[ColumnGroup]:
    return [
        ColumnGroup(q_start=101, q_end=150,
                    x_start=0.11,  # <- mova para esquerda/direita
                    x_end=0.42,    # <- borda direita da coluna D
                    y_start=0.01,  # <- topo da Q101
                    y_end=0.99),   # <- base da Q150
        ...
    ]
```

Os valores são **normalizados** (0.0 a 1.0 = 0% a 100% da imagem). Ajuste em passos de 0.01.

---

## Estrutura do projeto

```
Alakazam/
├── main.py                  # entrada principal
├── requirements.txt
├── test_smoke.py            # testes rápidos
├── data/
│   ├── gabarito.json        # gabarito (preencha aqui)
│   └── results/             # resultados salvos
└── src/
    ├── config.py            # layouts e configurações
    ├── capture.py           # captura de câmera
    ├── sheet_detector.py    # detecção da folha + perspectiva
    ├── preprocessor.py      # binarização da imagem
    ├── omr_reader.py        # leitura das células marcadas
    ├── grader.py            # comparação com gabarito
    ├── display.py           # renderização dos resultados
    └── utils.py             # utilitários (salvar, order_points)
```

---

## Testes

```bash
python test_smoke.py
```

Saída esperada:
```
PASS  grader
PASS  order_points
PASS  preprocessor
PASS  save JSON
PASS  save CSV
PASS  omr two-column layout
PASS  layout presets

All smoke tests passed.
```
