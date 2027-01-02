import itertools
import os
import re
import sys
import threading
import time
from pathlib import Path

import chromadb
import ollama
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # memuat variabel dari .env ke os.environ
 
MODEL_EMBEDDING = "embeddinggemma"
MODEL_CHAT = os.getenv("MODEL_CHAT", "deepseek-v4-flash")
JUMLAH_CHUNK = 3
MAKS_CHUNK_RANGKUMAN = 10

# Kata yang tidak menyiratkan topik spesifik; dipakai untuk mendeteksi
# permintaan "jelaskan @dokumen" yang berarti minta ringkasan seluruh isi.
KATA_UMUM = {
    "jelaskan", "mengenai", "tentang", "isi", "dokumen", "berkas", "file",
    "apa", "itu", "saja", "dong", "ya", "tolong", "dan", "di", "dari",
    "untuk", "yang", "adalah", "sebutkan", "rangkum", "rangkuman", "ringkas",
    "ringkasan", "baca", "lihat", "cek", "semua", "keseluruhan", "isi",
}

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
    "4. Jika informasi tidak ada di konteks, jawab: 'Maaf Bos, informasi tersebut tidak ditemukan di dokumen.'\n"
    "5. Jangan pernah menambahkan informasi di luar konteks."
)
 
client = chromadb.PersistentClient(path="chroma_db")
koleksi = client.get_collection(name="dokumen", embedding_function=None)

daftar_sumber = sorted(
    {m["sumber"] for m in koleksi.get(include=["metadatas"])["metadatas"] if m and "sumber" in m}
)


def _kunci(teks):
    """Buang semua simbol/spasi dan kecilkan huruf."""
    return re.sub(r"[^a-z0-9]", "", teks.lower())


SAMBUNG = r"[\s\-_&.,/]*(?:(?:dan|and)[\s\-_&.,/]*)?"


def pola_kandidat(alias):
    """Pola regex longgar untuk alias, dari kata pertama sampai lengkap.

    'Kebijakan & Kepatuhan Internal' menghasilkan pola untuk 'Kebijakan',
    'Kebijakan Kepatuhan', dan 'Kebijakan Kepatuhan Internal'. Simbol, spasi,
    dan kapitalisasi boleh ada atau tidak, sehingga @panduankaryawan,
    @Panduan Karyawan, dan @panduan-karyawan.txt cocok semua.
    """
    bagian = [re.escape(b) for b in re.split(r"[^A-Za-z0-9]+", alias) if b]
    return [
        r"(?<!\w)@" + SAMBUNG.join(bagian[:i]) + r"(?=\s|$|[,.;:!?])"
        for i in range(1, len(bagian) + 1)
    ]


def siapkan_alias(daftar):
    """Daftar (alias, nama_asli) dari nama lengkap dan nama tanpa ekstensi."""
    pasangan = []
    for nama in daftar:
        for bentuk in {nama, Path(nama).stem}:
            if bentuk:
                pasangan.append((bentuk, nama))
    return pasangan


def pisahkan_sebutan(teks, alias):
    """Cari '@namafile' di pertanyaan, boleh disingkat.

    Mengembalikan (pertanyaan_bersih, nama_file|None, kandidat_ambigu|None).
    """
    calon = []
    for nama_alias, nama_asli in alias:
        for pola in pola_kandidat(nama_alias):
            cocok = re.search(pola, teks, flags=re.IGNORECASE)
            if cocok and len(_kunci(cocok.group(0))) >= 3:
                calon.append((len(cocok.group(0)), cocok.start(), cocok.end(), nama_asli))
    if not calon:
        return teks, None, None

    terpanjang = max(c[0] for c in calon)
    terbaik = [c for c in calon if c[0] == terpanjang]
    dokumen = sorted({c[3] for c in terbaik})
    if len(dokumen) > 1:
        return teks, None, dokumen

    bersih = (teks[:terbaik[0][1]] + teks[terbaik[0][2]:]).strip()
    # buang sisa kata sambung/tanda baca di awal pertanyaan, mis. "@dok dan apa isinya"
    bersih = re.sub(r"^(?:dan|and)\b[\s\-_&.,/]*", "", bersih, flags=re.IGNORECASE).strip()
    return bersih, dokumen[0], None


def perlu_rangkuman(teks):
    """True jika sisa pertanyaan tidak menyebut topik apa pun (mis. 'jelaskan mengenai')."""
    kata = set(re.findall(r"[a-z]+", teks.lower()))
    return not (kata - KATA_UMUM)


alias_sumber = siapkan_alias(daftar_sumber)

print("Tanya apa saja tentang dokumen anda. Ketik 'keluar' untuk berhenti.")
print(f"Dokumen tersedia: {', '.join(daftar_sumber)}")
print("Sebutkan '@namafile' (boleh disingkat, mis. @panduankaryawan) untuk membatasi pencarian ke satu dokumen.")
 
while True:
    pertanyaan = input("\nAnda: ").strip()
    if not pertanyaan:
        continue
    if pertanyaan.lower() in ("keluar", "exit"):
        break

    pertanyaan_asli = pertanyaan
    pertanyaan, sumber_dipilih, kandidat = pisahkan_sebutan(pertanyaan, alias_sumber)
    if kandidat:
        print(f"Nama dokumen ambigu. Mungkin maksud Anda: {', '.join(kandidat)}")
        continue
    if sumber_dipilih is None and re.search(r"(?<!\w)@\S+", pertanyaan_asli):
        print(f"Dokumen tidak dikenal. Tersedia: {', '.join(daftar_sumber)}")
        continue

    # 1. Retrieval: cari chunk yang paling mirip dengan pertanyaan
    if sumber_dipilih and perlu_rangkuman(pertanyaan):
        # "@namafile" tanpa topik -> pakai seluruh isi dokumen
        print(f"(Membaca seluruh isi: {sumber_dipilih})")
        isi = koleksi.get(
            where={"sumber": sumber_dipilih}, include=["documents", "metadatas"]
        )
        potongan = isi["documents"][:MAKS_CHUNK_RANGKUMAN]
        sumber = [meta["sumber"] for meta in isi["metadatas"][:MAKS_CHUNK_RANGKUMAN]]
        pertanyaan = f"Rangkum isi dokumen {sumber_dipilih}."
    else:
        t0 = time.perf_counter()
        vektor = ollama.embed(model=MODEL_EMBEDDING, input=pertanyaan)
        print(f"[{time.perf_counter()-t0:.2f}s] embed")

        t1 = time.perf_counter()
        if sumber_dipilih:
            jumlah = len(koleksi.get(where={"sumber": sumber_dipilih}, include=[])["ids"])
            print(f"(Hanya mencari di: {sumber_dipilih})")
            hasil = koleksi.query(
                query_embeddings=vektor["embeddings"],
                n_results=max(1, min(JUMLAH_CHUNK, jumlah)),
                where={"sumber": sumber_dipilih},
            )
        else:
            hasil = koleksi.query(
                query_embeddings=vektor["embeddings"],
                n_results=JUMLAH_CHUNK,
            )
        print(f"[{time.perf_counter()-t1:.2f}s] query")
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

    # Spinner jalan di thread latar agar terminal tidak terlihat "hang"
    # saat InferenceHub menahan seluruh respons (relay buffering) sebelum
    # mengirim teks sekaligus. Berhenti begitu token teks pertama datang.
    stop_animasi = threading.Event()

    def animasi():
        for c in itertools.cycle("|/-\\"):
            if stop_animasi.is_set():
                break
            sys.stdout.write(f"\rAI: {c} menunggu jawaban...")
            sys.stdout.flush()
            time.sleep(0.08)
        sys.stdout.write("\r" + " " * 30 + "\r")  # hapus baris spinner

    t_animasi = threading.Thread(target=animasi, daemon=True)
    t_animasi.start()

    t1 = time.perf_counter()
    stream = client_chat.chat.completions.create(
        model=MODEL_CHAT, messages=pesan, temperature=0, stream=True,
    )
    print(f"[{time.perf_counter()-t1:.2f}s] TTFB API")
    teks_penuh = ""
    for bagian in stream:
        if not bagian.choices:
            continue
        delta = bagian.choices[0].delta
        if delta is None or not delta.content:
            continue
        # token teks pertama datang -> matikan spinner, mulai tampilkan jawaban
        if not teks_penuh:
            stop_animasi.set()
            t_animasi.join(timeout=1)
            sys.stdout.write("\rAI: ")
            sys.stdout.flush()
        teks_penuh += delta.content
        print(delta.content, end="", flush=True)   # kalau ada teks, langsung tampil
    stop_animasi.set()  # aman: pastikan spinner mati walau tidak ada teks sama sekali
    t_animasi.join(timeout=1)
    print()  # newline setelah jawaban
    print(f"\n(Sumber: {', '.join(sorted(set(sumber)))})")
