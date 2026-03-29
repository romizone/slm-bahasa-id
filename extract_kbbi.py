"""
Ekstrak teks KBBI dari PDF untuk training SLM
==============================================
Mengekstrak definisi dari PDF KBBI (Balai Pustaka)
dan menghasilkan file teks bersih untuk training.

Usage:
    python extract_kbbi.py
    python extract_kbbi.py --pdf /path/to/kbbi.pdf
    python extract_kbbi.py --pdf /path/to/kbbi.pdf --output ./kbbi_raw.txt
"""

import re
import os
import sys
import argparse
import fitz  # PyMuPDF


def extract_pdf_text(pdf_path, start_page=17, end_page=None):
    """Ekstrak teks dari semua halaman kamus (skip halaman awal/pendahuluan)."""
    doc = fitz.open(pdf_path)
    total = doc.page_count

    if end_page is None:
        end_page = total

    print(f"📖 Membuka: {pdf_path}")
    print(f"   Total halaman: {total}")
    print(f"   Mengekstrak halaman {start_page}-{end_page}...")

    all_text = []
    for i in range(start_page - 1, min(end_page, total)):
        page = doc[i]
        text = page.get_text("text")
        all_text.append(text)

        if (i + 1) % 200 == 0:
            print(f"   ... halaman {i + 1}/{total}")

    doc.close()
    raw = "\n".join(all_text)
    print(f"   Raw text: {len(raw):,} karakter")
    return raw


def clean_kbbi_text(raw_text):
    """Bersihkan teks KBBI menjadi definisi yang bisa dipakai training."""

    # Hapus nomor halaman (baris yang hanya berisi angka)
    text = re.sub(r'^\s*\d{1,4}\s*$', '', raw_text, flags=re.MULTILINE)

    # Gabungkan baris yang terpotong (hyphenation)
    text = re.sub(r'-\n\s*', '', text)

    # Gabungkan semua jadi satu baris panjang
    text = re.sub(r'\n', ' ', text)

    # Bersihkan spasi berlebihan
    text = re.sub(r' +', ' ', text)

    # Pola kata lema KBBI: kata tebal di awal entri, biasanya diikuti
    # tanda part-of-speech (n, v, a, adv, num, p, pron) atau angka definisi
    # Contoh: "abad n 1 masa seratus tahun..."
    # Juga menangkap entri dengan superscript: "1bisa a mampu..."
    # Split di setiap kata lema baru
    # Pattern: batas kata baru dimulai dengan huruf kecil diikuti spasi dan POS tag
    entry_pattern = re.compile(
        r'(?:^|\s)(?=\d*[a-z][a-z-]+\s+'  # kata lema (mungkin didahului angka)
        r'(?:'
        r'/[^/]+/\s*'  # pelafalan /.../ opsional
        r')?'
        r'(?:'
        r'(?:n|v|a|adv|num|p|pron|ark|kl|Jk|Jw|Mk|Mn|Sd|Bl)\s'  # POS tag
        r'|'
        r'(?:n|v|a)\s+\d'  # POS tag diikuti angka
        r'|'
        r'(?:n|v|a)\s+(?:Dok|Fis|Kim|Bio|Man|Ek|Huk|Ling|Mus|Pol|Tek|Bot|Zool)\s'  # POS + domain
        r'))'
    )

    # Pendekatan lebih sederhana: split per kalimat/definisi yang cukup panjang
    # Setiap baris di file output = satu teks training
    # Pecah teks besar menjadi potongan ~200-500 karakter

    entries = []

    # Split berdasarkan titik koma yang sering jadi pemisah definisi di KBBI
    # dan juga berdasarkan panjang teks
    chunks = text.split('; ')
    current = []
    current_len = 0

    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue

        current.append(chunk)
        current_len += len(chunk)

        # Kalau sudah cukup panjang, simpan sebagai satu entri
        if current_len >= 150:
            entry = '; '.join(current).strip()
            if len(entry) >= 30:
                entries.append(entry)
            current = []
            current_len = 0

    # Flush sisa
    if current:
        entry = '; '.join(current).strip()
        if len(entry) >= 30:
            entries.append(entry)

    print(f"   Entri mentah: {len(entries):,}")
    return entries


def build_training_texts(entries):
    """Konversi entri kamus menjadi teks training yang natural."""
    training_texts = []

    for entry in entries:
        # Skip entri yang terlalu pendek atau hanya simbol
        if len(entry) < 20:
            continue

        # Hitung rasio huruf (skip baris noise)
        alpha_count = sum(1 for c in entry if c.isalpha())
        if alpha_count / max(len(entry), 1) < 0.4:
            continue

        # Bersihkan singkatan umum KBBI untuk jadi lebih natural
        cleaned = entry
        # Ganti singkatan part-of-speech
        cleaned = re.sub(r'\bn\b(?=\s+[0-9a-z])', 'nomina', cleaned)
        cleaned = re.sub(r'\bv\b(?=\s+[0-9a-z])', 'verba', cleaned)
        cleaned = re.sub(r'\ba\b(?=\s+[0-9a-z])', 'adjektiva', cleaned)
        cleaned = re.sub(r'\badv\b', 'adverbia', cleaned)
        cleaned = re.sub(r'\bkl\b', 'klasik', cleaned)
        cleaned = re.sub(r'\bkp\b', 'kependekan', cleaned)
        cleaned = re.sub(r'\bcak\b', 'percakapan', cleaned)

        # Ganti singkatan umum lain
        cleaned = re.sub(r'\byg\b', 'yang', cleaned)
        cleaned = re.sub(r'\bdsb\b', 'dan sebagainya', cleaned)
        cleaned = re.sub(r'\bdl\b', 'dalam', cleaned)
        cleaned = re.sub(r'\bdr\b', 'dari', cleaned)
        cleaned = re.sub(r'\bdng\b', 'dengan', cleaned)
        cleaned = re.sub(r'\bdng\b', 'dengan', cleaned)
        cleaned = re.sub(r'\bkpd\b', 'kepada', cleaned)
        cleaned = re.sub(r'\bpd\b', 'pada', cleaned)
        cleaned = re.sub(r'\bspt\b', 'seperti', cleaned)
        cleaned = re.sub(r'\bttg\b', 'tentang', cleaned)
        cleaned = re.sub(r'\btt\b', 'tentang', cleaned)
        cleaned = re.sub(r'\bthd\b', 'terhadap', cleaned)
        cleaned = re.sub(r'\bsbg\b', 'sebagai', cleaned)
        cleaned = re.sub(r'\bsb\b', 'sebuah', cleaned)
        cleaned = re.sub(r'\bkrn\b', 'karena', cleaned)
        cleaned = re.sub(r'\bmsl\b', 'misalnya', cleaned)
        cleaned = re.sub(r'\btsb\b', 'tersebut', cleaned)
        cleaned = re.sub(r'\bdll\b', 'dan lain-lain', cleaned)
        cleaned = re.sub(r'\bpb\b', 'peribahasa', cleaned)

        # Hapus referensi silang (→)
        cleaned = re.sub(r'→\s*\w+', '', cleaned)

        # Hapus tanda superscript angka di awal kata
        cleaned = re.sub(r'^\d+', '', cleaned)

        # Bersihkan spasi berlebih lagi
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()

        if len(cleaned) >= 20:
            training_texts.append(cleaned)

    print(f"   Teks training: {len(training_texts):,}")
    return training_texts


def save_texts(texts, output_path):
    """Simpan teks training ke file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for text in texts:
            f.write(text + '\n')

    size = os.path.getsize(output_path)
    print(f"💾 Disimpan: {output_path}")
    print(f"   Jumlah teks: {len(texts):,}")
    print(f"   Ukuran file: {size:,} bytes ({size/1024/1024:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Ekstrak KBBI PDF ke teks training")
    parser.add_argument("--pdf", default=os.path.expanduser(
        "~/Downloads/[Balai_Pustaka]_Kamus_besar_bahasa_Indonesia(b-ok.org).pdf"
    ))
    parser.add_argument("--output", default="./kbbi_raw.txt")
    parser.add_argument("--start-page", type=int, default=17,
                        help="Halaman mulai (skip pendahuluan)")
    parser.add_argument("--end-page", type=int, default=None)
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print(f"❌ File tidak ditemukan: {args.pdf}")
        sys.exit(1)

    print("=" * 60)
    print("📚 Ekstraksi KBBI untuk Training SLM")
    print("=" * 60)

    # Step 1: Ekstrak teks dari PDF
    raw_text = extract_pdf_text(args.pdf, args.start_page, args.end_page)

    # Step 2: Bersihkan dan pecah jadi entri
    entries = clean_kbbi_text(raw_text)

    # Step 3: Konversi ke teks training
    training_texts = build_training_texts(entries)

    # Step 4: Simpan
    save_texts(training_texts, args.output)

    # Stats
    print("\n" + "=" * 60)
    print("📊 Statistik:")
    total_chars = sum(len(t) for t in training_texts)
    avg_len = total_chars / max(len(training_texts), 1)
    print(f"   Total karakter: {total_chars:,}")
    print(f"   Rata-rata panjang: {avg_len:.0f} karakter/teks")
    print(f"   Teks terpendek: {min(len(t) for t in training_texts)} karakter")
    print(f"   Teks terpanjang: {max(len(t) for t in training_texts)} karakter")

    # Preview
    print("\n📝 Preview (5 teks pertama):")
    for i, t in enumerate(training_texts[:5]):
        print(f"   [{i+1}] {t[:100]}...")

    print(f"\n✅ Selesai! Gunakan file ini untuk training:")
    print(f"   python train.py")


if __name__ == "__main__":
    main()
