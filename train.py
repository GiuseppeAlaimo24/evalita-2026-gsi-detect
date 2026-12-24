
import json                                                      
import random                                                    
import numpy as np                                              
import torch                                                     
import torch.nn as nn                                            
from torch.optim import AdamW    
from sklearn.utils.class_weight import compute_class_weight                                
from transformers import AutoTokenizer, get_linear_schedule_with_warmup 
from dataset import get_dataloaders, get_project_root, load_config
from metrics import calcolo_classification_metrics, calcolo_regression_metrics
from models import build_model, count_parameters

# funzione che fissa il seed di nunpy, random e torch per garantire la riproducibilità dei risultati
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # se è disponibile una GPU, fisso anche il seed per tutte le GPU 
        torch.cuda.manual_seed_all(seed)


#  funzione che valuta il modello su un'epoca calcolando la loss media e le metriche 
def evaluate_epoch(model, dataloader, criterion, task, device):
    model.eval()  # imposta il modello in modalità di valutazione, disabilitando il dropout 
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad(): # disabilita il calcolo dei gradienti per la valutazione
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}  # Spostiamo tutti i tensori del batch sul dispositivo attivo 

            # Forward pass del modello
            outputs = model(
                input_ids=batch["input_ids"], # passiamo gli input_ids al modello
                attention_mask=batch["attention_mask"], # passiamo la maschera di attenzione al modello
                token_type_ids=batch.get("token_type_ids"),  # passiamo i token_type_ids al modello (0 o 1)
            )

            if task == "classification":
                targets = batch["labels"]  # passo le etichette reali al modello per il calcolo della loss
                loss = criterion(outputs, targets)  # calcolo della loss tra le predizioni del modello e le etichette reali
                preds = torch.argmax(outputs, dim=-1) # calcolo delle predizioni del modello prendendo l'indice della classe (da 0 a 5) con il logit(punteggio) più alto
            
            else: # se il task è di regressione
                targets = batch["gs_value"]  # passo i valori reali al modello per il calcolo della loss
                loss = criterion(outputs, targets) # calcolo della loss tra le predizioni del modello e i valori reali
                preds = outputs  # le predizioni del modello sono direttamente i valori continui previsti


            total_loss += loss.item() * batch["input_ids"].size(0)  # moltiplico la loss per la dimensione del batch per ottenere la loss totale su tutti i campioni del batch
            all_preds.extend(preds.cpu().numpy().tolist())   # aggiungo le predizioni del batch alla lista di tutte le predizioni, convertendole in numpy e poi in lista
            all_targets.extend(targets.cpu().numpy().tolist()) # aggiungo le etichette reali del batch alla lista di tutte le etichette

    avg_loss = total_loss / len(dataloader.dataset) # calcolo della loss media sull'intero dataset di valutazione

    if task == "classification":
        metrics = calcolo_classification_metrics(all_targets, all_preds)
    else:
        metrics = calcolo_regression_metrics(all_targets, all_preds)

    return avg_loss, metrics


# funzione principale che addestra e valida un singolo modello su un singolo task
def train_modello_singolo(model_type, task, cfg, tokenizer, device):

    root_dir = get_project_root() # otteniamo la cartella principale del progetto per costruire i percorsi dei file di input/output
    set_seed(cfg["data"]["seed"])

    # Prepariamo le cartelle di output per checkpoint e storico metriche
    out_dir = root_dir / cfg["paths"]["output_dir"]
    ckpt_dir = out_dir / "checkpoints"
    hist_dir = out_dir / "history"
    ckpt_dir.mkdir(parents=True, exist_ok=True) # crea la cartella dei checkpoint se non esiste già, con l'opzione parents=True per creare anche eventuali cartelle madri mancanti
    hist_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / f"{task}_{model_type}_best.pt" # percorso completo del file di checkpoint del modello migliore 
    hist_path = hist_dir / f"{task}_{model_type}_history.json" # percorso completo del file di storico delle metriche del modello

    # Prepariamo i DataLoader (Train 80%, Validation 20% il Test resta isolato)
    train_loader, val_loader, _, (train_ds, _, _) = get_dataloaders(  # otteniamo i DataLoader per il training, la validazione e il test, insieme al dataset di training completo
        dev_path=root_dir / cfg["paths"]["dev_set"],
        test_path=root_dir / cfg["paths"]["test_set"],
        tokenizer=tokenizer,
        task=task,
        batch_size=cfg["training"]["batch_size"],
        max_length=cfg["data"]["max_length"],
        val_size=cfg["data"]["val_size"],
        seed=cfg["data"]["seed"],
    )

    # Istanziamo il modello con Dropout, passando anche strategia di pooling, layer da sbloccare e dimensione hidden della BiLSTM
    model = build_model(
        model_type=model_type, # tipo di modello da costruire (static_emb, bilstm, frozen_bert, parziale_bert, finetune_bert)
        pretrained_id=cfg["model"]["pretrained_id"],
        task=task,
        dropout=cfg["model"]["dropout"],
        pooling=cfg["model"]["pooling"],                  # letto direttamente da config.yaml
        unfreeze_layers=cfg["model"]["unfreeze_layers"],  # letto direttamente da config.yaml
        bilstm_hidden=cfg["model"]["bilstm_hidden"],
    ).to(device) 

    total_p, train_p = count_parameters(model)  # calcoliamo il numero totale di parametri del modello e il numero di parametri addestrabili (quelli che richiedono il calcolo dei gradienti)

    # Selezioniamo learning rate ed epoche in base al tipo di architettura:
    # - Per i modelli leggeri con encoder congelato (static_emb, bilstm, frozen_bert) usiamo un lr più alto e addestriamo solo la testa lineare
    # - Per il fine-tuning parziale (parziale_bert) usiamo un lr intermedio
    # - Per il fine-tuning completo usiamo lr piccolo per preservare i pesi pre-addestrati di BERT
    if model_type in ["static_emb", "bilstm", "frozen_bert"]:
        lr = float(cfg["training"]["head_lr"]) if task == "classification" else float(cfg["training"]["reg_head_lr"])
        epochs = int(cfg["training"]["head_epochs"])
    elif model_type == "parziale_bert":
        lr = float(cfg["training"]["partial_lr"])
        epochs = int(cfg["training"]["epochs"])
    else: # se il modello è finetune bert
        lr = float(cfg["training"]["lr"])
        epochs = int(cfg["training"]["epochs"])

    if task == "classification":
        # Calcoliamo i pesi bilanciati solo sul training set per non ignorare le classi rare ('sexual', 'relational')
        y_train = np.array([int(train_ds[i]["labels"]) for i in range(len(train_ds))])
        pesi_classi = compute_class_weight(class_weight="balanced", classes=np.arange(6), y=y_train)
        pesi_tensor = torch.tensor(pesi_classi, dtype=torch.float, device=device)
        
        criterion = nn.CrossEntropyLoss(weight=pesi_tensor) # la loss Entropia Incrociata è adatta per problemi di classificazione multi-classe
        metrica_primaria = "f1_macro"
    else:
        criterion = nn.MSELoss() # la loss MSE è adatta per problemi di regressione
        metrica_primaria = "nmse_score" # la metrica primaria per la regressione è la metrica normalizzata invertita della MSE (NMSE) che va da 0 a 1, dove valori vicini a 1 indicano errore basso

    # Ottimizzatore AdamW con Weight Decay sui soli parametri addestrabili
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad], # selezioniamo solo i parametri addestrabili del modello (quelli che richiedono il calcolo dei gradienti)
        lr=lr,
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    # Scheduler lineare con warmup 
    total_steps = len(train_loader) * epochs  # calcoliamo il numero totale di passi di addestramento come il numero di batch per epoca moltiplicato per il numero di epoche
    warmup_steps = int(total_steps * float(cfg["training"]["warmup_ratio"])) # calcoliamo il numero di passi di warmup come una percentuale (warmup_ratio) del numero totale di passi di addestramento
    scheduler = get_linear_schedule_with_warmup(  # crea uno scheduler lineare
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    print(f"TASK: {task.upper()} | MODELLO: {model_type} (Addestrabili: {train_p:,d}/{total_p:,d})")
    print(f"LR: {lr} | Epoche max: {epochs} | Patience: {cfg['training']['patience']} | Device: {device}")
    print(f"==================================================================")

    best_val_loss = float("inf")        # inizializziamo la migliore validation loss a +infinito
    best_val_score = -float("inf")
    best_epoch = 0
    epoche_senza_miglioramento = 0      # inizializziamo il contatore delle epoche senza miglioramento a 0 per monitorare l'early stopping
    patience = int(cfg["training"]["patience"])

    # Dizionario per salvare le curve di apprendimento e verificare l'assenza di overfitting
    history = {
        "model_type": model_type,
        "task": task,
        "train_loss": [],
        "val_loss": [],
        "train_score": [],
        "val_score": [],
    }

# Addestramento del modello per un numero massimo di epoche, con early stopping basato sulla metrica di validazione
    for epoch in range(1, epochs + 1):
        model.train()
        loss_cumulativa = 0.0  # loss cumulativa per l'epoca corrente
        train_preds = []
        train_targets = [] 

        for batch in train_loader:
            optimizer.zero_grad() # azzeriamo i gradienti dei parametri del modello

            # Spostiamo i tensori del batch sul dispositivo attivo
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch.get("token_type_ids"), 
            )

            if task == "classification":
                targets = batch["labels"]
                loss = criterion(outputs, targets)
                preds = torch.argmax(outputs, dim=-1)
            else:
                targets = batch["gs_value"]
                loss = criterion(outputs, targets)
                preds = outputs

            
            loss.backward() # backpropagazione del gradiente per calcolare i gradienti dei parametri del modello rispetto alla loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # limita la norma dei gradienti a 1.0 per evitare il problema dell'esplosione dei gradienti durante l'addestramento

            optimizer.step() # aggiorna i pesi del modello 
            scheduler.step() # aggiorna il learning rate 

            loss_cumulativa += loss.item() * batch["input_ids"].size(0)        # moltiplichiamo la loss per la dimensione del batch per ottenere la loss totale su tutti i campioni del batch
            train_preds.extend(preds.detach().cpu().numpy().tolist())       # aggiungiamo le predizioni del batch alla lista di tutte le predizioni, convertendole in numpy e poi in lista    
            train_targets.extend(targets.detach().cpu().numpy().tolist())   # aggiungiamo le etichette reali del batch alla lista di tutte le etichette

        # Calcolo delle metriche di fine epoca su Training e Validation Set
        train_loss = loss_cumulativa / len(train_ds) # calcoliamo la loss media sull'intero dataset di training 
        if task == "classification":
            train_metrics = calcolo_classification_metrics(train_targets, train_preds)
        else:
            train_metrics = calcolo_regression_metrics(train_targets, train_preds)

        # RICHIAMO LA FUNZIONE CREATA PRIMA PER CALCOLARE LA LOSS MEDIA E LE METRICHE SUL DATASET DI VALIDAZIONE
        val_loss, val_metrics = evaluate_epoch(model, val_loader, criterion, task, device) # calcoliamo la loss media e le metriche sul dataset di validazione

        train_score = train_metrics[metrica_primaria] # estraiamo la metrica primaria dal dizionario delle metriche di training
        val_score = val_metrics[metrica_primaria]

        # Salviamo le metriche di training e validazione per l'epoca corrente nello storico
        history["train_loss"].append(train_loss)  
        history["val_loss"].append(val_loss)
        history["train_score"].append(train_score)
        history["val_score"].append(val_score)

        print(
            f"Epoca {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} ({metrica_primaria}: {train_score:.4f}) | "
            f"Val Loss: {val_loss:.4f} ({metrica_primaria}: {val_score:.4f})"
        )

        # Salviamo su disco il checkpoint quando migliora la metrica ufficiale su validation (F1-Macro in classificazione, NMSE Score in regressione)
        if val_score > best_val_score:
            best_val_score = val_score
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            epoche_senza_miglioramento = 0  # resettiamo il contatore delle epoche senza miglioramento a 0 perché abbiamo appena salvato un nuovo modello migliore
        else:
            epoche_senza_miglioramento += 1  # incrementiamo il contatore delle epoche senza miglioramento perché la metrica di validazione non è migliorata rispetto a prima
            if epoche_senza_miglioramento >= patience:  # se il numero di epoche senza miglioramento supera la soglia di pazienza, interrompiamo l'addestramento
                print(
                    f" Early Stopping attivato all'epoca {epoch:02d} "
                    f"(nessun miglioramento su {metrica_primaria} per {patience} epoche)."
                )
                break

    # Salviamo lo storico delle metriche per i grafici
    history["best_epoch"] = best_epoch
    history["best_val_score"] = best_val_score
    history["best_val_loss"] = best_val_loss
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(
        f"Miglior modello salvato (Epoca {best_epoch:02d}, "
        f"{metrica_primaria}: {best_val_score:.4f}, Val Loss: {best_val_loss:.4f}) -> {ckpt_path.name}"
    )



if __name__ == "__main__":
    root_dir = get_project_root()
    cfg = load_config(root_dir / "configs" / "config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo selezionato per l'addestramento: {device}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_id"])

    tasks = ["classification", "regression"]
    model_types = ["static_emb", "bilstm", "frozen_bert", "parziale_bert", "finetune_bert"]

    # addestriamo tutti i modelli per entrambi i task
    for task in tasks:
        for m_type in model_types: 
            train_modello_singolo(m_type, task, cfg, tokenizer, device)

    print("\nAddestramento completato con successo per tutti i modelli!")