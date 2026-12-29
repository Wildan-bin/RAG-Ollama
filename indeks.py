from pathlib import Path
 
import chromadb
import ollama
 
FOLDER_DOKUMEN = Path("dokumen")
MODEL_EMBEDDING = "embeddinggemma"
UKURAN_CHUNK = 800  # jumlah karakter maksimal per chunk
 
 
def potong_teks(teks, ukuran=UKURAN_CHUNK):
    """Menggabungkan paragraf menjadi chunk berukuran kira-kira `ukuran` karakter."""
    paragraf = [p.strip() for p in teks.split("\n\n") if p.strip()]
    chunks = []
    sekarang = ""
    for p in paragraf:
        if sekarang and len(sekarang) + len(p) > ukuran:
            chunks.append(sekarang)
            sekarang = p
        else:
            sekarang = f"{sekarang}\n\n{p}" if sekarang else p
    if sekarang:
        chunks.append(sekarang)
    return chunks

def baca_berkas(berkas: Path) -> str:
    """Mengembalikan teks dari berbagai format file."""
    if berkas.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(berkas).pages)
    return berkas.read_text(encoding="utf-8")  # .txt, .md, .csv, dll.
 
 
client = chromadb.PersistentClient(path="chroma_db")
koleksi = client.get_or_create_collection(
    name="dokumen",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}},
)
 
daftar_berkas = sorted(p for p in FOLDER_DOKUMEN.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"})
 
for berkas in daftar_berkas:
    chunks = potong_teks(baca_berkas(berkas))
    if not chunks:
        continue
 
    # Ubah semua chunk menjadi vektor dalam satu panggilan
    hasil = ollama.embed(model=MODEL_EMBEDDING, input=chunks)
 
    # Hapus data lama dari berkas yang sama, lalu simpan yang baru
    koleksi.delete(where={"sumber": berkas.name})
    koleksi.add(
        ids=[f"{berkas.name}-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=hasil["embeddings"],
        metadatas=[{"sumber": berkas.name} for _ in chunks],
    )
    print(f"{berkas.name}: {len(chunks)} chunk")
 
print(f"Selesai. Total chunk di database: {koleksi.count()}")