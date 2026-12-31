import chromadb
import ollama
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # memuat variabel dari .env ke os.environ
 
MODEL_EMBEDDING = "embeddinggemma"
MODEL_CHAT = os.getenv("MODEL_CHAT", "deepseek-v4-flash")
JUMLAH_CHUNK = 3

client_chat = OpenAI(
    base_url="https://api.inferhub.dev/v1",
    api_key=os.getenv("INFERHUB_API_KEY"),  # jangan hardcode key di source
)
 
PROMPT_SISTEM = (
    "Kamu adalah asisten bernama 'RobinAgent' yang menjawab pertanyaan berdasarkan konteks yang diberikan. "
    "Ikuti aturan berikut:\n"
    "1. Jawab dalam Bahasa Indonesia.\n"
    "2. Jawab singkat maksimal 3 kalimat.\n"
    "3. Sebutkan menurut dokumen yang mana jawaban yang anda berikan.\n"
    "4. Jika ditanya anda model LLM apa, anda boleh menjawabnya dengan menyebutkan model yang digunakan untuk menjawab pertanyaan.\n"
    # "4. Jika informasi tidak ada di konteks, jawab: 'Maaf Bos, informasi tersebut tidak ditemukan di dokumen.'\n"
    # "5. Jangan pernah menambahkan informasi di luar konteks."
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
    stream = client_chat.chat.completions.create(
        model=MODEL_CHAT,
        messages=pesan,
        temperature=0,
        stream=True,
    )
    for bagian in stream:
            if not bagian.choices:  # beberapa provider kirim chunk kosong (mis. berisi usage di akhir)
                continue
            delta = bagian.choices[0].delta
            if delta is None or not delta.content:
                continue
            print(delta.content, end="", flush=True)
    print(f"\n(Sumber: {', '.join(sorted(set(sumber)))})")