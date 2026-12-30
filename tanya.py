import chromadb
import ollama
 
MODEL_EMBEDDING = "embeddinggemma"
MODEL_CHAT = "llama3.2"
JUMLAH_CHUNK = 3
 
PROMPT_SISTEM = (
    "Kamu adalah asisten bernama 'RobinAgent' yang menjawab pertanyaan HANYA berdasarkan konteks yang diberikan. "
    "Ikuti aturan berikut:\n"
    "1. Jawab dalam Bahasa Indonesia.\n"
    "2. Jawab singkat maksimal 3 kalimat.\n"
    "3. Sebutkan 'Menurut dokumen: ...' sebelum menjawab.\n"
    "4. Jika informasi tidak ada di konteks, jawab: 'Maaf Bos, informasi tersebut tidak ditemukan di dokumen.'\n"
    "5. Jangan pernah menambahkan informasi di luar konteks."
)
 
client = chromadb.PersistentClient(path="chroma_db")
koleksi = client.get_collection(name="dokumen", embedding_function=None)
 
print("Tanya apa saja tentang dokumen anda. Ketik 'keluar' untuk berhenti.")
 
while True:
    pertanyaan = input("\nAnda: ").strip()
    if not pertanyaan:
        continue
    if pertanyaan.lower() in ("keluar", "exit"):
        break
 
    # 1. Retrieval: cari chunk yang paling mirip dengan pertanyaan
    vektor = ollama.embed(model=MODEL_EMBEDDING, input=pertanyaan)
    hasil = koleksi.query(
        query_embeddings=vektor["embeddings"],
        n_results=JUMLAH_CHUNK,
    )
    potongan = hasil["documents"][0]
    sumber = [meta["sumber"] for meta in hasil["metadatas"][0]]
 
    # 2. Augmentation: sisipkan chunk tersebut ke dalam prompt
    konteks = "\n\n---\n\n".join(potongan)
    pesan = [
        {"role": "system", "content": PROMPT_SISTEM},
        {"role": "user", "content": f"Konteks:\n{konteks}\n\nPertanyaan: {pertanyaan}"},
    ]
 
    # 3. Generation: minta model menjawab secara streaming
    print("AI: ", end="", flush=True)
    for bagian in ollama.chat(model=MODEL_CHAT, messages=pesan, stream=True):
        print(bagian["message"]["content"], end="", flush=True)
    print(f"\n(Sumber: {', '.join(sorted(set(sumber)))})")