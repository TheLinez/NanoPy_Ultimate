import re
import time
import serial
import sentencepiece as spm

PORT = "COM6"
BAUD = 115200
MODEL_PATH = "tok_py320.model"

sp = spm.SentencePieceProcessor(model_file=MODEL_PATH)
eot_id = sp.piece_to_id("<|endoftext|>")

def format_py(raw_text):
    text = raw_text.strip()
    text = re.sub(r'\s*(def\s+\w+\()', r'\n\1', text)
    text = re.sub(r'(\)\s*->\s*[^:]+:|\):)\s*("""[^"]*""")', r'\1\n    \2', text)
    text = re.sub(r'("""[^"]*""")\s*(return|if|for|while|try|with|[a-zA-Z_]\w*\s*=)', r'\1\n    \2', text)
    text = re.sub(r'(\):)\s*(return|if|for|while|try|with|[a-zA-Z_]\w*\s*=)', r'\1\n    \2', text)
    return text.strip()

print(f"Подключаюсь к {PORT}...")
ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(2)
ser.reset_input_buffer()

print("=== NanoPy-S3 Ultimate (Русский промпт -> Python на ESP32-S3) ===")
print("Примеры: Функция вычитания | проверка порта | бинарный поиск | хеш sha256")
print("Введи задачу по-русски (или 'exit' для выхода):\n")

while True:
    task = input("NanoPy > ").strip()
    if task.lower() in ("exit", "quit"):
        break
    if not task:
        continue

    prompt = f"<|endoftext|># {task}\n"
    ids = sp.encode(prompt, out_type=int)
    payload = ",".join(map(str, ids)) + "\n"

    ser.reset_input_buffer()
    ser.write(payload.encode("utf-8"))
    ser.flush()

    generated_ids = []
    stats_line = ""
    empty_reads = 0

    while True:
        raw = ser.readline()
        if not raw:
            empty_reads += 1
            if empty_reads > 15:
                print("[Таймаут: плата не ответила. Проверь COM-порт или нажми RST]")
                break
            continue
        empty_reads = 0
        line = raw.decode("utf-8", errors="ignore").strip()
        if not line or line in ("START_GEN", "READY_FOR_TOKENS"):
            continue
        if line.startswith("STATS:"):
            stats_line = line.replace("STATS:", "")
            continue
        if line == "END_GEN":
            break
        if line.isdigit():
            token_id = int(line)
            if token_id == eot_id:
                break
            generated_ids.append(token_id)

    raw_code = sp.decode(generated_ids)
    pretty_code = format_py(raw_code)

    print("\n--- Сгенерированный Python-код ---")
    print(pretty_code)
    print("----------------------------------")
    if stats_line:
        print(f"[ESP32-S3] {stats_line}\n")

ser.close()
