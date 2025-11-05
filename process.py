import os
import time
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker import HierarchicalChunker
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text, Integer, String, Text, Index
from sqlalchemy.orm import DeclarativeBase, mapped_column, Session
from pgvector.sqlalchemy import VECTOR

# --- Configurações ---
DB_USER = "postgres"
DB_PASS = "postgres"
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "chunck_db"
PDF_FILE_PATH = "documento.pdf"

VECTOR_DIMENSION = 384
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"


# --- Modelo do banco ---
class Base(DeclarativeBase):
    pass


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = mapped_column(Integer, primary_key=True)
    source_pdf = mapped_column(String)
    chunk_text = mapped_column(Text)  # agora suporta texto longo e multilinha
    embedding = mapped_column(VECTOR(VECTOR_DIMENSION))

    __table_args__ = (
        Index(
            "hnsw_index_on_embedding",
            embedding,
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


# --- Setup do banco ---
def setup_database():
    """
    Conecta ao banco, ativa a extensão pgvector e cria a tabela.
    """
    print(f"Conectando ao banco de dados: {DB_HOST}...")
    for _ in range(5):
        try:
            engine = create_engine(DATABASE_URL)
            with engine.connect() as connection:
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
                Base.metadata.create_all(connection)
                connection.commit()
            print("Banco de dados configurado com sucesso (extensão 'vector' e tabela 'document_chunks').")
            return engine
        except Exception as e:
            print(f"Falha ao conectar ao banco, tentando novamente em 5s... Erro: {e}")
            time.sleep(5)

    raise Exception("Não foi possível conectar ao banco de dados após várias tentativas.")


# --- Processamento principal ---
def process_and_store_pdf(engine, file_path):
    """
    Função principal: carrega, processa, fragmenta e armazena o PDF.
    """
    print(f"Iniciando processamento do PDF: {file_path}")
    converter = DocumentConverter()
    conv_res = converter.convert(file_path)

    document = conv_res.document
    print(f"Docling processou o PDF. Total de páginas: {len(document.pages)}")

    # Exporta o JSON estruturado do documento
    json_output = document.model_dump_json(indent=2)
    with open("documento_saida.json", "w", encoding="utf-8") as f:
        f.write(json_output)
    print("JSON estruturado salvo em 'documento_saida.json'")

    # --- Fragmentação hierárquica respeitando a sequência do JSON ---
    print("Iniciando fragmentação hierárquica (chunking)...")
    chunker = HierarchicalChunker(
        chunk_size=256,
        chunk_overlap=25,
        group_by_section=False
    )

    chunks_generator = chunker.chunk(document)
    chunks = list(chunks_generator)

    # Ordena chunks conforme posição no documento original
    chunks.sort(key=lambda c: (getattr(c, "page_number", 0), getattr(c, "start_char", 0)))

    if not chunks:
        print("Nenhum chunk de texto foi gerado. Verifique o PDF.")
        return

    print(f"Documento dividido em {len(chunks)} chunks.")

    # Extrai textos dos chunks
    chunk_texts = [chunk.text for chunk in chunks]

    # --- Geração de embeddings ---
    print(f"Carregando modelo de embedding: '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Gerando embeddings para todos os chunks... (isso pode demorar)")
    embeddings = model.encode(chunk_texts, show_progress_bar=True)
    print("Embeddings gerados.")

    # --- Inserção no banco ---
    print("Iniciando inserção no banco de dados pgvector...")
    with Session(engine) as session:
        # Apaga registros antigos do mesmo PDF
        session.query(DocumentChunk).filter(DocumentChunk.source_pdf == file_path).delete()
        session.commit()

        db_objects = []
        for i, text_chunk in enumerate(chunk_texts):
            clean_text = (
                text_chunk.replace("\r\n", os.linesep)
                .replace("\r", os.linesep)
                .replace("\n", os.linesep)
            )
            db_chunk = DocumentChunk(
                source_pdf=file_path,
                chunk_text=clean_text,
                embedding=embeddings[i],
            )
            db_objects.append(db_chunk)

        session.add_all(db_objects)
        session.commit()

    print(f"✅ Sucesso! {len(db_objects)} chunks e vetores foram salvos no banco '{DB_NAME}'.")


# --- Execução ---
if __name__ == "__main__":
    if not os.path.exists(PDF_FILE_PATH):
        print(f"Erro: Arquivo PDF não encontrado em '{PDF_FILE_PATH}'")
    else:
        db_engine = setup_database()
        if db_engine:
            process_and_store_pdf(db_engine, PDF_FILE_PATH)
