"""
Pipeline RAG para el sistema de chatbot del menú del restaurante
"""
from dotenv import load_dotenv
import os
from typing import List, Dict, Any
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableMap


class RAGPipeline:
    """Pipeline completo para el sistema RAG del menú del restaurante"""
    
    def __init__(self, data_dir: str = "./data"):
        """
        Inicializa el pipeline RAG
        
        Args:
            data_dir: Directorio donde se encuentra el PDF y se almacenará ChromaDB
        """
        load_dotenv()
        self.data_dir = data_dir
        self.pdf_path = os.path.join(data_dir, "menu.pdf")
        self.chroma_dir = os.path.join(data_dir, "chroma_db")
        self.collection_name = "menu_collection"
        
        self.embeddings = None
        self.llm = None
        self.vectorstore = None
        self.retriever = None
        self.chain = None
        
        # Verificar que existe la API key
        if "GOOGLE_API_KEY" not in os.environ:
            print("❌ GOOGLE_API_KEY no está configurada en las variables de entorno")
            print(os.getenv("GOOGLE_API_KEY"))
            raise ValueError("GOOGLE_API_KEY no está configurada en las variables de entorno")
    
    def load_and_process_pdf(self) -> List[str]:
        """
        Carga y procesa el PDF del menú
        
        Returns:
            Lista de fragmentos de texto procesados
        """
        print(f"📄 Cargando PDF desde: {self.pdf_path}")
        
        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(f"No se encontró el archivo PDF en: {self.pdf_path}")
        
        # Leer PDF
        reader = PdfReader(self.pdf_path)
        pdf_texts = [page.extract_text().strip() for page in reader.pages if page.extract_text()]
        pdf_texts = [text for text in pdf_texts if text]
        full_text = "\n\n".join(pdf_texts)
        
        # Dividir texto en fragmentos
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_text(full_text)
        
        print(f"✅ PDF procesado: {len(chunks)} fragmentos creados")
        return chunks
    
    def initialize_models(self, model_name: str = "gemini-2.5-flash"):
        """
        Inicializa los modelos de embeddings y LLM
        
        Args:
            model_name: Nombre del modelo Gemini a usar
        """
        print(f"🤖 Inicializando modelos...")
        
        self.llm = ChatGoogleGenerativeAI(model=model_name)
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        
        print(f"✅ Modelos inicializados: {model_name}")
    
    def create_vectorstore(self, chunks: List[str], force_recreate: bool = False):
        """
        Crea o carga el vectorstore de ChromaDB
        
        Args:
            chunks: Lista de fragmentos de texto
            force_recreate: Si es True, recrea la base de datos aunque exista
        """
        # Verificar si ya existe la base de datos
        db_exists = os.path.exists(self.chroma_dir)
        
        if db_exists and not force_recreate:
            print(f"📦 Cargando vectorstore existente desde: {self.chroma_dir}")
            self.vectorstore = Chroma(
                persist_directory=self.chroma_dir,
                collection_name=self.collection_name,
                embedding_function=self.embeddings
            )
        else:
            print(f"🔨 Creando nuevo vectorstore en: {self.chroma_dir}")
            documents = [Document(page_content=chunk) for chunk in chunks]
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.chroma_dir,
                collection_name=self.collection_name
            )
        
        print(f"✅ Vectorstore configurado correctamente")
    
    def setup_retriever(self, k: int = 5):
        """
        Configura el retriever para buscar documentos relevantes
        
        Args:
            k: Número de documentos a recuperar
        """
        if self.vectorstore is None:
            raise ValueError("Vectorstore no inicializado. Ejecuta create_vectorstore() primero.")
        
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        print(f"✅ Retriever configurado (k={k})")
    
    def create_chain(self):
        """Crea la cadena RAG completa"""
        if self.retriever is None:
            raise ValueError("Retriever no inicializado. Ejecuta setup_retriever() primero.")
        
        # Crear el retrieve runnable
        retrieve = RunnableMap({
            "context": lambda x: self.retriever.invoke(x["question"]),
            "question": lambda x: x["question"]
        })
        
        # Definir prompt
        prompt_template = """Utiliza el siguiente contexto para responder la pregunta.

Si no sabes la respuesta, simplemente di que no lo sabes.

{context}

Pregunta: {question}
Respuesta:"""
        
        # Crear chat prompt
        chat_prompt = ChatPromptTemplate.from_messages([
            ("system", "Eres un asistente útil del restaurante. Responde de manera amable y precisa sobre el menú."),
            ("user", prompt_template),
        ])
        
        # Crear output parser
        output_parser = StrOutputParser()
        
        # Crear cadena RAG
        self.chain = retrieve | chat_prompt | self.llm | output_parser
        
        print(f"✅ Cadena RAG creada correctamente")
    
    def initialize(self, force_recreate_db: bool = False):
        """
        Inicializa todo el pipeline RAG
        
        Args:
            force_recreate_db: Si es True, recrea la base de datos aunque exista
        """
        print("🚀 Iniciando pipeline RAG...")
        
        # Crear directorio de datos si no existe
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Inicializar modelos
        self.initialize_models()
        
        # Verificar si necesitamos procesar el PDF
        db_exists = os.path.exists(self.chroma_dir)
        
        if not db_exists or force_recreate_db:
            # Procesar PDF
            chunks = self.load_and_process_pdf()
            # Crear vectorstore
            self.create_vectorstore(chunks, force_recreate=force_recreate_db)
        else:
            # Solo cargar vectorstore existente
            self.vectorstore = Chroma(
                persist_directory=self.chroma_dir,
                collection_name=self.collection_name,
                embedding_function=self.embeddings
            )
            print(f"✅ Vectorstore cargado desde: {self.chroma_dir}")
        
        # Configurar retriever
        self.setup_retriever()
        
        # Crear cadena
        self.create_chain()
        
        print("✅ Pipeline RAG inicializado completamente")
    
    def ask(self, question: str) -> str:
        """
        Hace una pregunta al sistema RAG
        
        Args:
            question: Pregunta del usuario
            
        Returns:
            Respuesta generada por el sistema
        """
        if self.chain is None:
            raise ValueError("Pipeline no inicializado. Ejecuta initialize() primero.")
        
        return self.chain.invoke({"question": question})
    
    def get_relevant_docs(self, question: str) -> List[Document]:
        """
        Obtiene los documentos relevantes para una pregunta
        
        Args:
            question: Pregunta del usuario
            
        Returns:
            Lista de documentos relevantes
        """
        if self.retriever is None:
            raise ValueError("Retriever no inicializado.")
        
        return self.retriever.invoke(question)
    
    def is_ready(self) -> bool:
        """Verifica si el pipeline está listo para usarse"""
        return (
            self.embeddings is not None and
            self.llm is not None and
            self.vectorstore is not None and
            self.retriever is not None and
            self.chain is not None
        )


# Instancia global del pipeline (singleton)
_pipeline_instance = None


def get_rag_pipeline(data_dir: str = "./data") -> RAGPipeline:
    """
    Obtiene o crea la instancia del pipeline RAG (patrón singleton)
    
    Args:
        data_dir: Directorio de datos
        
    Returns:
        Instancia del pipeline RAG
    """
    global _pipeline_instance
    
    if _pipeline_instance is None:
        _pipeline_instance = RAGPipeline(data_dir=data_dir)
    
    return _pipeline_instance