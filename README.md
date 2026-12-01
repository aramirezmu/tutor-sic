# Tutor SIC · Chatbot de estudio con BESSER Agentic Framework

Chatbot que ayuda a estudiar **Sistemas Inteligentes Computacionales (4200917)** respondiendo preguntas con base en las **diapositivas de la materia**. Está construido con [BESSER Agentic Framework (BAF)](https://github.com/BESSER-PEARL/BESSER-Agentic-Framework) y usa **RAG** (*Retrieval Augmented Generation*): busca los fragmentos de las diapositivas que responden la pregunta y le pide a un LLM gratuito (**Groq**, con Gemini como alternativa) que redacte la respuesta usando solo esa información. Si la respuesta no está en las diapositivas y la pregunta es del área (IA, computación), la busca en **Wikipedia** y avisa que viene de internet, con los enlaces.

**Chatbot publicado:** https://tutor-sic-unal.streamlit.app

| Componente | Técnica | Archivo |
|---|---|---|
| Lectura y limpieza de los PDF | PLN | `app/conocimiento.py` · apartados 3 y 4 del notebook |
| Representación del conocimiento | Embeddings multilingües + BM25 (recuperación híbrida) | `app/conocimiento.py` · apartado 5 |
| Agente | Máquina de estados de BAF (estados, eventos, transiciones) | `app/agente.py` · apartado 6 |
| Generación de respuestas | `HybridRAG` de BAF + LLM de Groq (`openai/gpt-oss-120b`, gratis) a través del conector `LLMGoogle` de BAF, compatible con OpenAI | `app/agente.py` · apartado 6 |
| Respaldo web | Búsqueda en Wikipedia cuando las diapositivas no tienen la respuesta | `app/agente.py` (`responder_con_web`) |
| Memoria de la conversación | Recuerda las últimas 4 preguntas; corrige la ortografía y completa preguntas de seguimiento ("¿y sus ventajas?") | `app/agente.py` (`preparar_pregunta`, estado `aclarar`) |
| Modo quiz | 3 preguntas de selección múltiple sobre un tema y corrección de las respuestas | `app/agente.py` (estados `quiz` y `corregir`) |
| Texto en imágenes | OCR (tesseract) de las diapositivas con poco texto al generar `fragmentos.json` | `app/conocimiento.py` (`leer_texto_de_imagen`) |
| Interfaz | Chat tipo mensajería (estudiante a la derecha, IA a la izquierda) | `app/web/` + `app/servidor_web.py` |
| Evaluación | Recall@k, MRR, calibración de umbral, rúbrica manual | apartado 7 del notebook |

---

## 1. Estructura del repositorio

```
├── README.md                ← esta guía de instalación
├── ChatbotSIC.ipynb         ← desarrollo y evaluación en Google Colab (apartados 1 a 9)
└── app/                     ← agente que se publica en la web
    ├── agente.py            ← agente BAF: LLM, RAG, estados y transiciones
    ├── conocimiento.py      ← carga de PDF, limpieza, fragmentación y embeddings
    ├── app_streamlit.py     ← página de chat para Streamlit Community Cloud (publicación gratuita)
    ├── servidor_web.py      ← sirve la página de chat (web/) y la conecta con el agente (local o Docker)
    ├── web/                 ← página de chat (HTML, CSS y JavaScript)
    ├── static/documentos/   ← AQUÍ VAN LOS PDF DE LAS DIAPOSITIVAS (las fuentes enlazan a ellos)
    ├── config.yaml          ← configuración de BAF
    ├── requirements.txt
    ├── Dockerfile           ← imagen Docker (alternativa de publicación)
    └── README.md            ← ficha para Hugging Face (solo si se usa Docker allí)
└── resultados/              ← métricas y preguntas de la evaluación (salida del apartado 9)
```

**Flujo:** el notebook explica, prueba y evalúa cada componente (y calibra el umbral). La carpeta `app/` contiene el mismo agente listo para publicarse.

```
Navegador ──(WebSocket /ws)──> servidor_web.py :7860 ──> agente BAF :8765 ──> RAG híbrido (Chroma + BM25) ──> LLM (Groq)
                                                                          └─ si no está en las diapositivas ──> Wikipedia
```

## 2. Requisitos

| Para | Necesitas |
|---|---|
| Clave del LLM (gratis) | Una cuenta y una clave de [Groq](https://console.groq.com/keys) (no pide tarjeta) |
| Notebook | Google Colab (no necesita GPU) |
| Agente en tu computador | Python 3.13 (recomendado) o 3.12, ~1,5 GB de disco, internet |
| Sitio público | Cuentas gratuitas en [GitHub](https://github.com) y [Streamlit Community Cloud](https://share.streamlit.io) |

> **Límites del plan gratuito de Groq:** limita las solicitudes y los tokens por minuto y por día (los valores cambian; se ven en console.groq.com). Para una demo de clase es suficiente; si se alcanza el límite, el tutor pide esperar un minuto.
>
> **¿Por qué Groq y no Gemini?** El proyecto empezó con Gemini (Google AI Studio), pero su cuota diaria gratuita se agotó durante la evaluación. El código sigue aceptando Gemini como alternativa (clave `GOOGLE_API_KEY`).

---

## 3. Parte A: notebook en Google Colab

1. Abre [colab.research.google.com](https://colab.research.google.com) → **Archivo → Subir notebook** → `ChatbotSIC.ipynb`.
2. Panel 🔑 **Secretos** (barra izquierda) → **Agregar secreto** → nombre `GROQ_API_KEY`, valor: tu clave de Groq → activa *Acceso del notebook*. En la celda de configuración debe quedar `PROVEEDOR_LLM = "groq"`.
3. **Entorno de ejecución → Ejecutar todas**. En el apartado 3 se te pedirá subir los PDF de las diapositivas.
4. El apartado 8 queda esperando preguntas: escribe y presiona Enter; escribe `salir` para continuar.
5. El apartado 9 descarga `preguntas_prueba.csv`, `evaluacion_manual.csv` y `config_calibrada.json`. Anota el **umbral calibrado**: lo usarás en el despliegue.

> **Alternativa con Gemini:** guarda una clave de [Google AI Studio](https://aistudio.google.com/apikey) como `GOOGLE_API_KEY` y cambia `PROVEEDOR_LLM = "gemini"`. Su cuota diaria gratuita es pequeña y puede no alcanzar para la evaluación completa.

**Tiempo aproximado:** 3 a 5 minutos (la primera vez descarga el modelo de embeddings, ~250 MB).

---

## 4. Parte B: correr el agente en tu computador

### 4.1 Copiar los PDF
Copia los PDF de las diapositivas en `app/static/documentos/`. Nómbralos con número y tema (`01_Conceptos_Generales.pdf`, `02_Agentes_Inteligentes.pdf`…): el nombre es el **tema** que el chatbot muestra en las fuentes.

### 4.2 Crear el entorno virtual e instalar

**Windows (PowerShell):**
```powershell
cd app
py -3.13 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
cd app
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4.3 Configurar la clave y ejecutar

**Windows (PowerShell):**
```powershell
$env:GROQ_API_KEY="tu-clave"
python agente.py
```

**Linux / macOS:**
```bash
export GROQ_API_KEY="tu-clave"
python agente.py
```

Abre **http://localhost:7860**. En la consola verás la traza de cada pregunta (`[traza] similitud=0.712 | pregunta=...`). Para detenerlo: `Ctrl + C`.

### 4.4 Opciones (variables de entorno)

| Variable | Por defecto | Efecto |
|---|---|---|
| `GROQ_API_KEY` | (obligatoria) | Clave de Groq. Alternativa: `GOOGLE_API_KEY` para usar Gemini |
| `MODELO_LLM` | `llama-3.3-70b-versatile` | Modelo de Groq. Si Groq lo retiró, el agente elige otro disponible y lo muestra en la consola (en la app publicada eligió `openai/gpt-oss-120b`) |
| `UMBRAL_SIMILITUD` | `0.30` | Similitud mínima para considerar que la pregunta es del temario (usa el valor calibrado en el notebook) |
| `BUSQUEDA_WEB` | `si` | Si las diapositivas no tienen la respuesta, buscar en Wikipedia (`no` para desactivarlo) |
| `CARPETA_DOCUMENTOS` | `app/static/documentos` | Carpeta de los PDF |
| `PUERTO_WEB` | `7860` | Puerto de la página de chat |
| `LLM_BASE_URL`, `LLM_API_KEY` | (vacías) | Usar cualquier otro proveedor compatible con OpenAI, por ejemplo un modelo local con Ollama (`LLM_BASE_URL=http://localhost:11434/v1`) para funcionar sin internet |

---

## 5. Parte C: publicar en un sitio público (Streamlit Community Cloud, gratis)

> Hugging Face Spaces dejó de ofrecer Spaces gratuitos con Docker, así que el chatbot se publica en **Streamlit Community Cloud**, que es gratuito y se conecta con el repositorio de GitHub. La página `app/app_streamlit.py` muestra el mismo chat tipo mensajería y habla con el mismo agente BAF.

**A. Subir el proyecto a GitHub**
1. Crea una cuenta en [github.com](https://github.com) (gratis).
2. Arriba a la derecha: **+ → New repository**. Nombre: `tutor-sic`, visibilidad **Public**, sin README. Presiona **Create repository**.
3. En la página del repositorio: **uploading an existing file**. Arrastra **todo el contenido** de la carpeta del proyecto (`app`, `resultados`, `ChatbotSIC.ipynb`, `README.md`, `.gitignore`) y presiona **Commit changes**.

**B. Publicar en Streamlit**
1. Entra a [share.streamlit.io](https://share.streamlit.io) con **Continue with GitHub** y autoriza el acceso.
2. **Create app → Deploy a public app from GitHub**:
   - *Repository*: `<tu-usuario>/tutor-sic`
   - *Branch*: `main`
   - *Main file path*: `app/app_streamlit.py`
   - *App URL*: elige un nombre, por ejemplo `tutor-sic`
3. **Advanced settings**:
   - *Python version*: **3.13**
   - *Secrets*: pega estas dos líneas (con tu clave de Groq entre comillas):
     ```toml
     GROQ_API_KEY = "tu-clave-de-groq"
     UMBRAL_SIMILITUD = "0.45"
     ```
4. **Deploy**. La primera vez tarda de 5 a 10 minutos (instala las librerías y descarga el modelo de embeddings).
5. El chatbot queda publicado en `https://<nombre-elegido>.streamlit.app`.

> **Nota:** las apps gratuitas de Streamlit se duermen si nadie las visita en un tiempo. Al abrir el enlace aparece un botón para despertarla; tarda uno o dos minutos. Para evitarlo, el repositorio trae la tarea `.github/workflows/mantener_despierta.yml`, que visita la app cada 6 horas (pestaña **Actions** de GitHub; si usas otro nombre de app, cambia `URL_APP` en ese archivo).
>
> Las fuentes de cada respuesta enlazan al PDF abierto en la diapositiva: Streamlit sirve la carpeta `app/static/` (opción `enableStaticServing` de `.streamlit/config.toml`).

> **Alternativa con Docker:** `app/Dockerfile` sirve para cualquier servicio que ejecute contenedores (por ejemplo, un Space de Hugging Face con plan PRO). En ese caso la página es `app/web/` servida por `servidor_web.py`.

---

## 6. Actualizar la base de conocimiento

1. Agrega, cambia o quita PDF en `app/static/documentos/` y ejecuta `python conocimiento.py` dentro de `app/` para regenerar `static/documentos/fragmentos.json` (el texto ya extraído de los PDF, que el servidor usa para arrancar rápido y con poca memoria). Si tienes instalados `tesseract` (con el idioma español) y `pdftoppm`, también lee el texto que está dentro de las imágenes de las diapositivas; si no, se omite ese paso. Si se te olvida, el agente lee los PDF directamente al arrancar.
2. Reinicia el agente (o sube los PDF al repositorio de GitHub: Streamlit se actualiza solo). El índice se construye al arrancar, así que no hay que exportar nada.
3. Opcional: vuelve a correr el notebook para recalibrar el umbral y actualizar las métricas.

---

## 7. Solución de problemas

| Problema | Causa | Solución |
|---|---|---|
| `Tuve un problema consultando el modelo de lenguaje` o `Hay muchas consultas` | Clave inválida o límite gratuito de Groq alcanzado | Revisa `GROQ_API_KEY` (en la consola debe decir `clave=cargada`); espera un minuto |
| `0 fragmentos de 0 temas` en la consola | No hay PDF en `app/static/documentos/` | Copia los PDF (paso 4.1) |
| Responde "No encontré ese tema" a preguntas válidas | Umbral alto o PDF escaneados (imágenes sin texto) | Baja `UMBRAL_SIMILITUD`; si los PDF son imágenes, instala tesseract y regenera `fragmentos.json` (sección 6) |
| La página dice "desconectado · reintentando…" | El agente se está iniciando o se detuvo | Espera unos segundos; revisa la consola |
| En Streamlit: la app no arranca | Falta el secreto o la versión de Python no es 3.13 | Revisa *Settings → Secrets* y *Manage app → logs* |
| `Address already in use` (puerto 7860 u 8765) | Hay otra instancia corriendo | Ciérrala o cambia `PUERTO_WEB` y el puerto de `config.yaml` |
| En Colab: errores de versiones al instalar | Se instaló BAF sin `--no-deps` | *Entorno de ejecución → Desconectar y borrar* y ejecutar de nuevo |

---

## 8. Créditos y licencias

- **BESSER Agentic Framework**: [github.com/BESSER-PEARL/BESSER-Agentic-Framework](https://github.com/BESSER-PEARL/BESSER-Agentic-Framework)
- **Embeddings**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache 2.0), vía FastEmbed
- **LLM**: [Groq](https://groq.com) (plan gratuito), modelo `openai/gpt-oss-120b`; Google Gemini como alternativa
- **Interfaz**: [marked](https://github.com/markedjs/marked) (MIT) y [DOMPurify](https://github.com/cure53/DOMPurify) (Apache 2.0 / MPL 2.0)
- **Referencia metodológica**: notebook *Modelo de detección de correos phishing mediante aprendizaje automático y PLN*
