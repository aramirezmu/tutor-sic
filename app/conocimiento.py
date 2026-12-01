"""
conocimiento.py - Base de conocimiento del chatbot (RAG).

Contiene las mismas funciones de los apartados 2 a 5 del notebook ChatbotSIC.ipynb:
carga de los PDF del temario, limpieza del texto, fragmentación (chunking),
embeddings y construcción del almacén vectorial (Chroma) que usa el RAG de BAF.
"""
import json
import os
import re
import unicodedata
import warnings

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

warnings.filterwarnings("ignore", message=".*Chroma.*deprecated.*")

#PARÁMETROS DE LA BASE DE CONOCIMIENTO (se justifican en los apartados 4 y 5 del notebook)
MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  #Multilingüe, liviano (ONNX, sin GPU)
TAMANO_FRAGMENTO = 900       #Caracteres por fragmento (una diapositiva suele caber en uno)
SOLAPAMIENTO = 150           #Caracteres compartidos entre fragmentos vecinos para no cortar ideas
MIN_CARACTERES_PAGINA = 40   #Páginas con menos texto (portadas, imágenes) se descartan


#----------------------------------------------------------------------
#2.1 CARGA DE DOCUMENTOS
#----------------------------------------------------------------------
def nombre_tema(nombre_archivo):
    """'03_Agentes_Inteligentes.pdf' -> 'Agentes Inteligentes'."""
    base = os.path.splitext(os.path.basename(nombre_archivo))[0]
    base = re.sub(r"^[\d\s._-]+", "", base)          #Se quita la numeración inicial
    return re.sub(r"[_-]+", " ", base).strip() or base


def numero_impreso(texto, pagina):
    """Número que aparece impreso en la diapositiva (puede no coincidir con la página del PDF si se
    quitaron diapositivas). Se busca una línea que sea solo un número cercano a la página; si no hay, None."""
    candidatos = [int(m) for m in re.findall(r"(?m)^\s*(\d{1,3})(?:\s*\[\d+\])?\s*$", texto)]
    cercanos = [n for n in candidatos if abs(n - pagina) <= 15]
    return min(cercanos, key=lambda n: abs(n - pagina)) if cercanos else None


MIN_CARACTERES_SIN_OCR = 150   #Diapositivas con menos texto suelen tenerlo dentro de imágenes


def leer_texto_de_imagen(ruta_pdf, pagina):
    """OCR (reconocimiento óptico de caracteres) de una diapositiva: lee el texto que está dentro de
    imágenes, tablas o diagramas. Usa los programas pdftoppm (poppler) y tesseract con idioma español.
    Si no están instalados, retorna "" (el OCR es opcional: solo se usa al generar fragmentos.json)."""
    import shutil
    import subprocess
    import tempfile
    if not (shutil.which("pdftoppm") and shutil.which("tesseract")):
        return ""
    with tempfile.TemporaryDirectory() as carpeta:
        imagen = os.path.join(carpeta, "diapositiva")
        subprocess.run(["pdftoppm", "-r", "150", "-gray", "-png", "-singlefile", "-f", str(pagina), "-l", str(pagina),
                        ruta_pdf, imagen], check=True, capture_output=True)
        salida = subprocess.run(["tesseract", imagen + ".png", "stdout", "-l", "spa+eng", "--psm", "3"],
                                capture_output=True, text=True)
    lineas = [l.strip() for l in salida.stdout.splitlines()]
    #Se descartan líneas de ruido (símbolos sueltos) que deja el OCR al leer dibujos
    texto = "\n".join(l for l in lineas if len(re.findall(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]", l)) >= 4)
    return re.sub(r"\blA\b", "IA", texto)   #Confusión típica del OCR: "lA" (ele) en lugar de "IA"


def cargar_pdfs(carpeta, ocr=False):
    """Lee todos los PDF de la carpeta. Retorna una lista de Document (uno por página).
    Con ocr=True, a las diapositivas con poco texto se les agrega el texto leído de sus imágenes."""
    paginas = []
    for archivo in sorted(os.listdir(carpeta)):
        if archivo.lower().endswith(".pdf"):
            for pagina in PyPDFLoader(os.path.join(carpeta, archivo)).load():
                pagina.metadata = {
                    "fuente": archivo,
                    "tema": nombre_tema(archivo),
                    "pagina": int(pagina.metadata.get("page", 0)) + 1,   #PyPDF numera desde 0
                }
                numero = numero_impreso(pagina.page_content, pagina.metadata["pagina"])
                if numero:
                    pagina.metadata["numero"] = numero   #Número que se ve en la diapositiva
                if ocr and len(limpiar_texto(pagina.page_content)) < MIN_CARACTERES_SIN_OCR:
                    extra = leer_texto_de_imagen(os.path.join(carpeta, archivo), pagina.metadata["pagina"])
                    if extra:
                        pagina.page_content += "\n" + extra
                        pagina.metadata["ocr"] = True
                paginas.append(pagina)
    return paginas


#----------------------------------------------------------------------
#2.2 PREPROCESAMIENTO DEL TEXTO (PLN)
#----------------------------------------------------------------------
def limpiar_texto(texto):
    """Limpia el texto extraído de una diapositiva sin cambiar su significado.
    A diferencia de un clasificador TF-IDF, aquí NO se quitan tildes ni stopwords:
    el modelo de embeddings y el LLM necesitan el texto natural."""
    texto = unicodedata.normalize("NFC", texto)
    texto = texto.replace("­", "")                        #Guiones invisibles
    texto = re.sub(r"(\w)-\n(\w)", r"\1\2", texto)             #Palabras cortadas al final de línea
    texto = re.sub(r"[•▪●■◦►✓]", "-", texto)                   #Viñetas -> guion
    texto = re.sub(r"https?://\S+", " ", texto)                #URLs
    texto = re.sub(r"[ \t]+", " ", texto)                      #Espacios repetidos
    texto = re.sub(r"\n\s*\n+", "\n", texto)                   #Líneas vacías
    return texto.strip()


def preprocesar(paginas):
    """Limpia cada página y descarta las que casi no tienen texto."""
    limpias = []
    for p in paginas:
        texto = limpiar_texto(p.page_content)
        if len(texto) >= MIN_CARACTERES_PAGINA:
            limpias.append(Document(page_content=texto, metadata=p.metadata))
    return limpias


#----------------------------------------------------------------------
#2.3 FRAGMENTACIÓN (CHUNKING)
#----------------------------------------------------------------------
def crear_divisor():
    return RecursiveCharacterTextSplitter(chunk_size=TAMANO_FRAGMENTO, chunk_overlap=SOLAPAMIENTO,
                                          separators=["\n\n", "\n", ". ", " ", ""])


def fragmentar(paginas):
    """Parte las páginas en fragmentos. A cada fragmento se le antepone el tema
    para que la búsqueda tenga contexto (p. ej. 'Tema: Lógica difusa')."""
    fragmentos = crear_divisor().split_documents(paginas)
    for i, f in enumerate(fragmentos):
        f.metadata["id"] = i
        f.page_content = f"Tema: {f.metadata['tema']}\n{f.page_content}"
    return fragmentos


#----------------------------------------------------------------------
#2.5 TOKENIZACIÓN PARA BM25 (búsqueda por palabras clave)
#----------------------------------------------------------------------
#Aquí SÍ se normaliza (minúsculas, sin tildes ni signos) y se quitan stopwords:
#BM25 compara palabras exactas, y "Perceptrón?" debe coincidir con "perceptron".
STOPWORDS = set("""a al algo algun alguna algunos ante antes como con contra cual cuales cuando de del desde
donde dos el ella ellas ellos en entre era es esa ese eso esta este esto estos fue ha hay la las le les lo los
mas me mi muy no nos o otra otro para pero por porque que quien se ser si sin sobre son su sus tambien te tiene
tu un una uno unos y ya explica explicame dime cual cuales diferencia entre ejemplo""".split())


def tokenizar_bm25(texto):
    texto = unicodedata.normalize("NFD", str(texto).lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return [t for t in re.findall(r"[a-z0-9ñ]+", texto) if t not in STOPWORDS]


#----------------------------------------------------------------------
#2.4 REPRESENTACIÓN VECTORIAL (EMBEDDINGS + ALMACÉN VECTORIAL)
#----------------------------------------------------------------------
def crear_embeddings(modelo=MODELO_EMBEDDINGS):
    from langchain_community.embeddings import FastEmbedEmbeddings
    #threads=1 y lotes pequeños: usa mucha menos memoria (importante en servidores gratuitos de 1 GB)
    return FastEmbedEmbeddings(model_name=modelo, threads=1, batch_size=16)


def crear_almacen(fragmentos, embeddings, nombre="temario_sic"):
    """Crea un almacén vectorial Chroma en memoria con similitud coseno."""
    import chromadb
    from langchain_community.vectorstores import Chroma
    cliente = chromadb.EphemeralClient()
    try:
        cliente.delete_collection(nombre)   #Si se ejecuta dos veces, no se duplican los fragmentos
    except Exception:
        pass
    almacen = Chroma(client=cliente, collection_name=nombre,
                     embedding_function=embeddings, collection_metadata={"hnsw:space": "cosine"})
    if fragmentos:
        almacen.add_documents(fragmentos)
    return almacen


ARCHIVO_FRAGMENTOS = "fragmentos.json"   #Fragmentos ya extraídos de los PDF (se genera con: python conocimiento.py)


def _huella_pdfs(carpeta):
    """Nombre y tamaño de cada PDF: si cambian, el archivo de fragmentos ya no sirve."""
    return sorted([a, os.path.getsize(os.path.join(carpeta, a))]
                  for a in os.listdir(carpeta) if a.lower().endswith(".pdf"))


def guardar_fragmentos(carpeta):
    """Lee los PDF una vez (con OCR de las imágenes, si tesseract está instalado) y guarda los
    fragmentos en static/documentos/fragmentos.json.
    Así el servidor no tiene que volver a leer los PDF al arrancar (ahorra tiempo y memoria)."""
    fragmentos = fragmentar(preprocesar(cargar_pdfs(carpeta, ocr=True)))
    datos = {"pdfs": _huella_pdfs(carpeta),
             "fragmentos": [{"texto": f.page_content, "metadata": f.metadata} for f in fragmentos]}
    with open(os.path.join(carpeta, ARCHIVO_FRAGMENTOS), "w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, ensure_ascii=False)
    return fragmentos


def cargar_fragmentos(carpeta):
    """Usa static/documentos/fragmentos.json si corresponde a los PDF actuales; si no, lee los PDF."""
    ruta = os.path.join(carpeta, ARCHIVO_FRAGMENTOS)
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as archivo:
            datos = json.load(archivo)
        if datos.get("pdfs") == _huella_pdfs(carpeta):
            return [Document(page_content=f["texto"], metadata=f["metadata"]) for f in datos["fragmentos"]]
    return fragmentar(preprocesar(cargar_pdfs(carpeta)))


def construir_base(carpeta, embeddings=None):
    """Pipeline completo: PDF -> páginas limpias -> fragmentos -> almacén vectorial."""
    fragmentos = cargar_fragmentos(carpeta)
    liberar_memoria()
    almacen = crear_almacen(fragmentos, embeddings or crear_embeddings())
    liberar_memoria()
    return almacen, fragmentos


def liberar_memoria():
    """Devuelve al sistema la memoria que quedó libre tras leer los PDF (solo Linux)."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def mejor_similitud(almacen, pregunta):
    """Similitud coseno (0 a 1) del fragmento más parecido a la pregunta."""
    resultados = almacen.similarity_search_with_relevance_scores(pregunta, k=1)
    return resultados[0][1] if resultados else 0.0


if __name__ == "__main__":
    #Regenera static/documentos/fragmentos.json después de agregar o cambiar PDF
    carpeta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "documentos")
    print(f"{len(guardar_fragmentos(carpeta))} fragmentos guardados en {ARCHIVO_FRAGMENTOS}")
