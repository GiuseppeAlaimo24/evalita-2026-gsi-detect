
import json                    
import re                       
from collections import Counter 
from pathlib import Path        
import numpy as np             
from transformers import AutoTokenizer 


# Funzione per leggere un file .jsonl, dove ogni riga è un oggetto JSON indipendente.

def load_jsonl(path):
    
    records = []
    # Apro il file in lettura ("r") con codifica UTF-8 per preservare lettere accentate ed emoji
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip(): # line.strip() rimuove spazi e ritorni a capo
                records.append(json.loads(line)) # json.loads() converte la stringa JSON della singola riga in un dizionario Python 
    return records

# funzione per trovare un file in una cartella e nelle sue sottocartelle dato il nome della cartella.
def trova_file(base_dir, filename):
    matches = list(Path(base_dir).rglob(filename)) # .rglob() esplora ricorsivamente tutte le sottocartelle cercando file con quel nome
    if not matches:
        raise FileNotFoundError(
            f"Impossibile trovare '{filename}' dentro '{base_dir}'. "
        )
    return matches[0]  # Restituisce il primo percorso trovato



# Definiamo il percorso della cartella base e cerchiamo i file dev_set e test_set
BASE_DIR = Path(__file__).resolve().parent # restituisce il percorso assoluto di questo file 
DEV_PATH = trova_file(BASE_DIR, "dev_set.jsonl")
TEST_PATH = trova_file(BASE_DIR, "test_set.jsonl")

print(f"Trovato dev_set : {DEV_PATH}")
print(f"Trovato test_set: {TEST_PATH}\n")

# Carichiamo in memoria entrambi i dataset come liste di dizionari dove ogni riga è un dizionario con chiavi: id, text, gs_category, gs_value, context 
dev_records = load_jsonl(DEV_PATH)
test_records = load_jsonl(TEST_PATH)

print(f"Esempi in dev_set.jsonl : {len(dev_records)}")
print(f"Esempi in test_set.jsonl: {len(test_records)}")
# Stampiamo le chiavi del primo record per vedere quali campi sono disponibili per ogni frase
print(f"Chiavi per record: {list(dev_records[0].keys())}")

# Controllo Data Leakage: estraiamo gli ID di dev e test
# L'operatore '&' calcola l'intersezione tra i due insiemi: deve essere 0 (nessun esempio in comune)
dev_ids = {r["id"] for r in dev_records}
test_ids = {r["id"] for r in test_records}
print(f"ID in comune tra dev e test: {len(dev_ids & test_ids)}")

# Stampiamo i primi 3 esempi del dev_set 
print("\n--- Primi 3 esempi da dev_set.jsonl ---")
for r in dev_records[:3]:
    print(f"ID={r['id']} | gs_category={r['gs_category']} | gs_value={r['gs_value']} | context={r.get('context')}")
    print(f"  text: {r['text']}\n")



# ANALISI DELLA DISTRIBUZIONE DEI TARGET (CLASSIFICAZIONE E REGRESSIONE)

# Contiamo quante volte compare ciascuna categoria ('gs_category') nel dev_set
print("--- Distribuzione gs_category (dev_set) ---")
cat_counts = Counter(r["gs_category"] for r in dev_records) 
for cat, count in cat_counts.most_common(): # .most_common() ordina le categorie dalla più frequente alla meno frequente
    print(f"  {cat:15} : {count:4d} ({count / len(dev_records) * 100:5.2f}%)")

# Contiamo la distribuzione dei punteggi continui ('gs_value', da 0 a 1) nel dev_set
print("\n--- Distribuzione gs_value (dev_set) ---")
val_counts = Counter(r["gs_value"] for r in dev_records)
for val in sorted(val_counts): # sorted() ordina i valori numerici in senso crescente (0, 0.25, 0.5, 0.75, 1)
    print(f"  {val:<6} : {val_counts[val]:4d} ({val_counts[val] / len(dev_records) * 100:5.2f}%)")

# Verifichiamo quanti esempi hanno un contesto esplicito ('with_context') e quanti no ('no_context')
if "context" in dev_records[0]:
    print("\n--- Distribuzione context (dev_set) ---")
    ctx_counts = Counter(r["context"] for r in dev_records)
    for ctx, count in ctx_counts.items():
        print(f"  {ctx:15} : {count:4d} ({count / len(dev_records) * 100:5.2f}%)")

# Controlliamo solo le proporzioni delle classi nel test_set per verificare che sia bilanciato come il dev_set
test_cat_counts = Counter(r["gs_category"] for r in test_records)
print("\n--- Distribuzione gs_category (test_set) ---")
for cat, count in test_cat_counts.most_common():
    print(f"  {cat:15} : {count:4d} ({count / len(test_records) * 100:5.2f}%)")



# ANALISI LESSICALE SUL DEV_SET 

WORD_RE = re.compile(r"[^\W\d_]+") # [^\W\d_]+ mantiene le lettere accentate e le emoji, ma esclude punteggiatura, numeri e underscore.

dev_texts = [r["text"] for r in dev_records] # Estraiamo la lista di tutti i testi del dev_set

# Convertiamo ogni frase in minuscolo (.lower()) ed estraiamo tutte le parole (token) in un'unica lista 
all_tokens = [tok for text in dev_texts for tok in WORD_RE.findall(text.lower())]

# Costruiamo il dizionario delle frequenze di ogni singola parola (vocabolario)
word_freq = Counter(all_tokens)

n_tokens = len(all_tokens)  # Numero totale di occorrenze di parole nel corpus (Tokens)
n_types = len(word_freq)    # Numero di parole distinte nel vocabolario (Types)

# Type/Token Ratio (TTR): misura la ricchezza/varietà lessicale (più è vicino a 1, meno parole si ripetono)
ttr = n_types / n_tokens if n_tokens > 0 else 0

# Hapax legomena: parole che compaiono UNA sola volta in tutto il corpus 
hapax = sum(1 for c in word_freq.values() if c == 1)

print("\n--- Analisi Lessicale (dev_set) ---")
print(f"  Totale token : {n_tokens}")
print(f"  Types (vocabolario): {n_types}")
print(f"  Type/Token Ratio (TTR): {ttr:.4f}")
print(f"  Hapax legomena (freq=1): {hapax} ({hapax / n_types * 100:.2f}% del vocabolario)")



# ANALISI DELLA LUNGHEZZA IN SUBWORD TOKEN

MODEL_ID = "dbmdz/bert-base-italian-cased"  # il modello Transformer pre-addestrato per la lingua italiana

# carichiamo il tokenizer associato a BERT italiano
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Tokenizziamo tutti i testi del dev_set in subword token (inclusi i token speciali [CLS] e [SEP]) e salviamo in un array NumPy la lunghezza di ogni frase
token_lengths = np.array([len(ids) for ids in tokenizer(dev_texts)["input_ids"]])

# Calcoliamo i percentili delle lunghezze solo sul dev_set 
# Questo ci permette di scegliere un valore di MAX_LENGTH che copra quasi tutte le frasi senza sprecare memoria e senza troncare frasi
print(f"\n Lunghezza sequenze in token su dev_set ({MODEL_ID}) ")
for q in [50, 90, 95, 99, 100]:
    print(f"  {q:3}th percentile: {np.percentile(token_lengths, q):4.0f} tokens")