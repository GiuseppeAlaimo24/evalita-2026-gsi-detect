import json                                     
from collections import Counter                  
from pathlib import Path                        
import yaml                                      
import torch                                    
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split 
from transformers import AutoTokenizer           


# Elenco ordinato delle 6 categorie di stereotipo
VALID_CATEGORIES = [
    "role",         # ID 0: stereotipi sui ruoli sociali e familiari
    "personality",  # ID 1: stereotipi sui tratti caratteriali ed emotivi
    "competence",   # ID 2: stereotipi sulle capacità cognitive e professionali
    "physical",     # ID 3: stereotipi sull'aspetto fisico
    "sexual",       # ID 4: stereotipi legati alla sfera sessuale
    "relational",   # ID 5: stereotipi sui comportamenti nelle relazioni interpersonali
]

# Dizionari bidirezionali per convertire facilmente tra stringa e intero (e viceversa)
LABEL2ID = {categoria: idx for idx, categoria in enumerate(VALID_CATEGORIES)} #  esempio: label="role" -> id = 0
ID2LABEL = {idx: categoria for idx, categoria in enumerate(VALID_CATEGORIES)}

# Valori di default (usati se non viene passato un file config.yaml)
DEFAULT_MODEL_ID = "dbmdz/bert-base-italian-cased"
DEFAULT_MAX_LENGTH = 176  # Ricavato esplorazione_dati.py : 99° percentile = 164 token, max dev = 173


# FUNZIONI PER CONFIGURAZIONE E CARICAMENTO DATI

def get_project_root(): # funzione per ottenere il percorso della cartella principale del progetto
    return Path(__file__).resolve().parent


def load_config(config_path=None): # funzione per caricare il file di configurazione YAML
    root = get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "config.yaml"
    with open(cfg_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path): # funzione per caricare un file JSONL e restituire una lista di dizionari
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records



# SPLIT STRATIFICATO SENZA DATA LEAKAGE
# Funzione che Carica dev_set.jsonl e test_set.jsonl ed esegue lo split Train / Validation esclusivamente su dev_set.jsonl,
# mantenendo test_set.jsonl completamente isolato per evitare data leakage.
def create_splits(dev_path, test_path, task="classification", val_size=0.2, seed=42): # task: 'classification' filtra le 6 categorie ecsludendo gli esempi con "no", 'regression' mantiene tutti gli esempi
    
    dev_records = load_jsonl(dev_path) # Carichiamo i record del dev_set.jsonl in una lista di dizionari
    test_records = load_jsonl(test_path) # Carichiamo i record del test_set.jsonl in una lista di dizionari

    if task == "classification":

        dev_records = [r for r in dev_records if r["gs_category"] in LABEL2ID]  # Filtriamo solo i record con categoria in LABEL2ID escludendo quelli con "no"
        test_records = [r for r in test_records if r["gs_category"] in LABEL2ID]
        stratify_labels = [r["gs_category"] for r in dev_records] # Usiamo la categoria come variabile di stratificazione per mantenere la stessa distribuzione di classi tra Train e Validation
    
    elif task == "regression":
        stratify_labels = [r["gs_category"] for r in dev_records] # Usiamo la categoria come variabile di stratificazione per mantenere la stessa distribuzione di classi tra Train e Validation, ma in questo caso manteniamo tutti i record (inclusi quelli con "no")
    else:
        raise ValueError("Il parametro 'task' deve essere 'classification' oppure 'regression'.")

    # Creiamo lo split Train / Validation sul dev_set.jsonl mantenendo test_set.jsonl isolato
    train_records, val_records = train_test_split(
        dev_records,
        test_size=val_size,
        random_state=seed,
        stratify=stratify_labels,
    )
    return train_records, val_records, test_records


# CLASSE GSIDataset serve per incapsulare i record testuali e convertirli in tensori PyTorch pronti per essere elaborati da un encoder Transformer (BERT italiano).
class GSIDataset(Dataset):

    # Inizializza il dataset con i record, il tokenizer e la lunghezza massima dei token.
    def __init__(self, records, tokenizer, max_length=DEFAULT_MAX_LENGTH):
        self.data = records            # Lista dei dizionari
        self.tokenizer = tokenizer     # Tokenizer subword di Hugging Face
        self.max_length = max_length   

    # Restituisce il numero totale di esempi nel dataset
    def __len__(self):
        return len(self.data)

    # Restituisce un singolo esempio tokenizzato e i relativi target (label e valore continuo) come tensori PyTorch.
    def __getitem__(self, idx):
        
        example = self.data[idx]  # Recupera il dizionario del singolo record (testo, contesto, categoria e punteggio) all'indice idx
        text = example["text"]    # Estrae la stringa di testo completa dall'esempio corrente

        # Se l'esempio include un contesto racchiuso tra parentesi quadre '[Contesto] Commento',
        # separiamo le due parti così BERT usa il token [SEP] e i token_type_ids (0 = contesto, 1 = commento)
        if example.get("context") == "with_context" and text.startswith("[") and "]" in text:
            fine_contesto = text.find("]")
            contesto = text[1:fine_contesto].strip() # strip rimuove spazi vuoti
            commento = text[fine_contesto + 1:].strip()

            # Verifichiamo che entrambe le parti non siano vuote prima di passarle come coppia al tokenizer
            if contesto and commento:
                testo_tokenizzato = self.tokenizer(
                    contesto,
                    commento,
                    truncation=True,
                    padding="max_length",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
            else:
                # passiamo frase singola nel caso una delle due parti risulti vuota
                testo_tokenizzato = self.tokenizer(
                    text,
                    truncation=True,
                    padding="max_length",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
        else:
            # Tokenizzazione del testo singolo (casi 'no_context') 
            testo_tokenizzato = self.tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )

        # Itera su ogni tensore in 'testo_tokenizzato' (input_ids, attention_mask, token_type_ids) e rimuove
        # la dimensione batch fittizia iniziale (passando da [1, max_length] a [max_length]) con .squeeze(0),
        # così il DataLoader potrà impilare correttamente gli esempi in batch di forma [batch_size, max_length]
        item = {key: value.squeeze(0) for key, value in testo_tokenizzato.items()}

        # Aggiungiamo il target per la classificazione (intero da 0 a 5, oppure -1 se 'no')
        categoria = example["gs_category"]
        label_id = LABEL2ID[categoria] if categoria in LABEL2ID else -1
        item["labels"] = torch.tensor(label_id, dtype=torch.long) # Converte l'ID della classe in un tensore PyTorch

        # Aggiungiamo il target continuo per la regressione (float32 in [0.0, 1.0])
        item["gs_value"] = torch.tensor(float(example["gs_value"]), dtype=torch.float) # Converte il valore continuo in un tensore PyTorch
        return item


# COSTRUZIONE DEI DATALOADER PYTORCH (TRAIN, VALIDATION, TEST)

# La funzione get_dataloaders() crea i tre split e i relativi PyTorch DataLoader.
def get_dataloaders(
    dev_path,
    test_path,
    tokenizer,
    task="classification",
    batch_size=16,
    max_length=DEFAULT_MAX_LENGTH,
    val_size=0.2,
    seed=42,
):
    train_rec, val_rec, test_rec = create_splits(
        dev_path, test_path, task=task, val_size=val_size, seed=seed
    )

    train_ds = GSIDataset(train_rec, tokenizer, max_length=max_length) # Creiamo il dataset PyTorch per il training
    val_ds = GSIDataset(val_rec, tokenizer, max_length=max_length) # Creiamo il dataset PyTorch per la validazione
    test_ds = GSIDataset(test_rec, tokenizer, max_length=max_length) # Creiamo il dataset PyTorch per il test

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True) # Creiamo il DataLoader per il training con shuffle=True per mescolare i dati ad ogni epoca
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False) # Creiamo il DataLoader per la validazione con shuffle=False per mantenere un ordine fisso e riproducibile
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False) # Creiamo il DataLoader Per il test con shuffle=False

    return train_loader, val_loader, test_loader, (train_ds, val_ds, test_ds) 


# Funzione principale per testare il caricamento dei dati e la creazione dei DataLoader.

if __name__ == "__main__":
    root_dir = get_project_root() # Otteniamo il percorso della cartella principale del progetto
    cfg = load_config(root_dir / "configs" / "config.yaml")  # Carichiamo il file di configurazione YAML
 
    # Troviamo i percorsi relativi rispetto alla root del repository
    dev_file = root_dir / cfg["paths"]["dev_set"]
    test_file = root_dir / cfg["paths"]["test_set"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_id"])  # Carichiamo il tokenizer pre-addestrato specificato nel file di configurazione YAML

    # Verifica Subtask Classificazione (6 categorie)
    clf_loaders = get_dataloaders(
        dev_file,
        test_file,
        tokenizer,
        task="classification",
        batch_size=cfg["training"]["batch_size"],
        max_length=cfg["data"]["max_length"], # lunghezza massima dei token per il tokenizer, specificata nel file di configurazione YAML
        val_size=cfg["data"]["val_size"],
        seed=cfg["data"]["seed"],
    )
    train_loader, _, _, (train_ds, val_ds, test_ds) = clf_loaders # Carichiamo i DataLoader e i dataset per il subtask di classificazione

    print(f"[SUBTASK CLASSIFICAZIONE] Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    for name, ds in [("Train", train_ds), ("Validation", val_ds)]:
        dist = Counter(ID2LABEL[int(ds[i]["labels"])] for i in range(len(ds)))
        print(f"  {name:10}: {dict(dist)}")

    # Verifica Main Task di Regressione (tutti i record)
    reg_loaders = get_dataloaders(
        dev_file,
        test_file,
        tokenizer,
        task="regression",
        batch_size=cfg["training"]["batch_size"],
        max_length=cfg["data"]["max_length"],
        val_size=cfg["data"]["val_size"],
        seed=cfg["data"]["seed"],
    )
    _, _, _, (reg_train, reg_val, reg_test) = reg_loaders # Carichiamo i DataLoader e i dataset per il main task di regressione
    print(f"\n[MAIN TASK REGRESSIONE]   Train: {len(reg_train)} | Val: {len(reg_val)} | Test: {len(reg_test)}")

    # Controllo delle dimensioni e dei tipi di dato di un singolo batch
    batch = next(iter(train_loader))
    print("\n--- Forme tensori primo batch ---")
    for k, v in batch.items():
        print(f"  {k:15} {tuple(v.shape)} {v.dtype}")