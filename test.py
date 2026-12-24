
import json                                       
import numpy as np                               
import matplotlib.pyplot as plt                   
import torch                                 
from matplotlib.ticker import MaxNLocator     
from transformers import AutoTokenizer            
from dataset import VALID_CATEGORIES, get_dataloaders, get_project_root, load_config
from metrics import calcolo_classification_metrics, calcolo_regression_metrics
from models import build_model, count_parameters




# Carica il miglior modello checkpoint salvato durante il train e lo valuta sull'intero test_set
def valuta_modello_su_test(model_type, task, cfg, tokenizer, device):
    
    root_dir = get_project_root()  # Otteniamo il percorso della cartella principale del progetto
    ckpt_path = root_dir / cfg["paths"]["output_dir"] / "checkpoints" / f"{task}_{model_type}_best.pt"  # Cerca il path del modello migliore checkpoint

    if not ckpt_path.exists():  # Controlliamo che il file del checkpoint esista
        raise FileNotFoundError(f"Checkpoint non trovato: {ckpt_path}. Esegui prima train.py.") 

    # Recuperiamo solo il DataLoader del Test Set (3 elemento restituito da get_dataloaders, ignorando train, val e i dataset grezzi con _)
    _, _, test_loader, (_, _, test_ds)= get_dataloaders(
        dev_path=root_dir / cfg["paths"]["dev_set"],        
        test_path=root_dir / cfg["paths"]["test_set"],      
        tokenizer=tokenizer,                                
        task=task,                                         
        batch_size=cfg["training"]["batch_size"],           
        max_length=cfg["data"]["max_length"],               
        val_size=cfg["data"]["val_size"],                   
        seed=cfg["data"]["seed"],                        
    )

    # Istanziamo la struttura dell'architettura scelta
    model = build_model(
        model_type=model_type,                              # Tipo di modello da istanziare ('static_emb', 'bilstm', 'frozen_bert', 'parziale_bert', 'finetune_bert')
        pretrained_id=cfg["model"]["pretrained_id"],       
        task=task,                                          
        dropout=cfg["model"]["dropout"],
        pooling=cfg["model"]["pooling"],                  
        unfreeze_layers=cfg["model"]["unfreeze_layers"],  # Numero di blocchi Transformer sbloccati 
        bilstm_hidden=cfg["model"]["bilstm_hidden"],      # Dimensione hidden della BiLSTM 
    ).to(device)

    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)  # Carichiamo il dizionario dei pesi (state_dict)
    model.load_state_dict(state_dict)  # Inseriamo i pesi addestrati dentro l'architettura del modello appena creata
    model.eval()  # Imposta il modello in modalità valutazione e disattiva il Dropout 

    all_preds = []    # Lista che raccoglierà tutte le predizioni del modello sull'intero test set
    all_targets = []  # Lista che raccoglierà tutte le etichette/valori reali dell'intero test set

    with torch.no_grad():  # Disabilita il calcolo dei gradienti 
        for batch in test_loader: 
            batch = {k: v.to(device) for k, v in batch.items()}  # Spostiamo tutti i tensori del batch corrente su CPU o GPU

            # Eseguiamo il forward pass per ottenere le predizioni del modello
            outputs = model(
                input_ids=batch["input_ids"],            
                attention_mask=batch["attention_mask"],  
                token_type_ids=batch.get("token_type_ids"),  
            )

            if task == "classification":  # 
                targets = batch["labels"]                # Estraiamo le classi reali (interi da 0 a 5)
                preds = torch.argmax(outputs, dim=-1)    # Selezioniamo per ogni frase l'indice della classe con il logit più alto
            else:  # task di regressione
                targets = batch["gs_value"]              # Estraiamo i valori continui reali in [0, 1]
                preds = outputs                          # Le predizioni sono direttamente i valori continui restituiti dalla sigmoide

            all_preds.extend(preds.cpu().numpy().tolist())      #  convertiamo le predizioni in lista Python e le aggiungiamo al totale
            all_targets.extend(targets.cpu().numpy().tolist())  # convertiamo le predizioni in lista Python e li aggiungiamo al totale

    if task == "classification":  
        metrics = calcolo_classification_metrics(all_targets, all_preds)
    else: 
        metrics = calcolo_regression_metrics(all_targets, all_preds)

    total_p, train_p = count_parameters(model)  # Calcoliamo il numero di parametri totali e addestrabili del modello
    metrics["total_params"] = total_p           # Aggiungiamo i parametri totali al dizionario delle metriche per la tabella finale
    metrics["trainable_params"] = train_p       # Aggiungiamo i parametri addestrabili al dizionario delle metriche per la tabella finale

    return metrics, all_preds, test_ds.data  # Restituiamo metriche, predizioni e record del test set


# GRAFICI DELLE CURVE DI APPRENDIMENTO CHE VERIFICA ASSENZA DI OVERFITTING
def salva_grafici_learning_curves(hist_dir, plots_dir, model_types):
   
    for task in ["classification", "regression"]:
        fig, axes = plt.subplots(1, len(model_types), figsize=(22, 4.5), sharey=False)
        fig.suptitle(f"Curve di Apprendimento (Train vs Validation Loss) - {task.upper()}", fontsize=13, fontweight="bold")

        for idx, m_type in enumerate(model_types):
            ax = axes[idx]
            hist_path = hist_dir / f"{task}_{m_type}_history.json"
            with open(hist_path, "r", encoding="utf-8") as f:
                hist = json.load(f)

            epochs = range(1, len(hist["train_loss"]) + 1)
            best_ep = hist["best_epoch"]

            ax.plot(epochs, hist["train_loss"], marker="o", label="Train Loss", color="#1f77b4")
            ax.plot(epochs, hist["val_loss"], marker="s", label="Validation Loss", color="#ff7f0e")
            ax.axvline(best_ep, linestyle="--", color="#2ca02c", label=f"Best Checkpoint (Ep. {best_ep})")

            ax.set_title(m_type, fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoca")
            ax.set_ylabel("Loss")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(fontsize=8)

        plt.tight_layout()
        out_file = plots_dir / f"learning_curves_{task}.png"
        plt.savefig(out_file, dpi=150)
        plt.close(fig)


# GRAFICO DELLE MATRICI DI CONFUSIONE SUL TEST SET (CLASSIFICAZIONE)
def salva_matrici_confusione(results_cls, plots_dir, model_types):
   
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))  # Griglia 2x3 per visualizzare comodamente tutte e 5 le matrici di confusione
    axes = axes.flatten()  # Appiattiamo la griglia in un array 1D per iterare sui modelli
    fig.suptitle("Matrici di Confusione sul Test Set (Subtask Classificazione)", fontsize=13, fontweight="bold")

    for idx, m_type in enumerate(model_types):
        ax = axes[idx]
        cm = results_cls[m_type]["confusion_matrix"]
        f1_m = results_cls[m_type]["f1_macro"]

        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{m_type}\n(F1-Macro: {f1_m:.4f})", fontsize=10, fontweight="bold")

        tick_marks = np.arange(len(VALID_CATEGORIES))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(VALID_CATEGORIES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(VALID_CATEGORIES, fontsize=8)

        # Inseriamo i conteggi numerici dentro ciascuna cella della matrice
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thresh else "black",
                )

        ax.set_ylabel("Categoria Reale")
        ax.set_xlabel("Categoria Predetta")
        
        # Nascondiamo l'ultimo riquadro vuoto della griglia 2x3 (avendo 5 modelli)
        for empty_idx in range(len(model_types), len(axes)):
            axes[empty_idx].axis("off")
    
    plt.tight_layout()
    out_file = plots_dir / "confusion_matrices_classification.png"
    plt.savefig(out_file, dpi=150)
    plt.close(fig)



# GRAFICO A BARRE COMPARATIVO DELLE METRICHE UFFICIALI SUL TEST SET
def salva_grafico_confronto_modelli(results_cls, results_reg, plots_dir, model_types):
   
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.suptitle("Confronto Finale delle Architetture su Test Set (EVALITA GSI:detect)", fontsize=13, fontweight="bold")

    colors = ["#7f8c8d", "#b55f0f", "#2980b9", "#8e44ad", "#27ae60"]  # 5 colori distinti per i 5 modelli 

    # Pannello sinistro: Classificazione (F1-Macro)
    f1_scores = [results_cls[m]["f1_macro"] for m in model_types]
    bars1 = axes[0].bar(model_types, f1_scores, color=colors, width=0.55)
    axes[0].set_title("Subtask Classificazione - F1-Macro (più alto = migliore)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("F1-Macro")
    axes[0].set_ylim(0, max(f1_scores + [0.1]) * 1.25)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    for bar, val in zip(bars1, f1_scores):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.4f}", ha="center", va="bottom", fontweight="bold")

    # Pannello destro: Regressione (NMSE Score)
    nmse_scores = [results_reg[m]["nmse_score"] for m in model_types]
    bars2 = axes[1].bar(model_types, nmse_scores, color=colors, width=0.55)
    axes[1].set_title("Main Task Regressione - NMSE Score (più alto = migliore)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("NMSE Score = 1 / (1 + NMSE)")
    axes[1].axhline(0.5, linestyle="--", color="#c0392b", linewidth=1.2, label="Predittore banale - media (NMSE = 1.0)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_ylim(0, 1.1)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    for bar, val in zip(bars2, nmse_scores):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    out_file = plots_dir / "test_comparison_summary.png"
    plt.savefig(out_file, dpi=150)
    plt.close(fig)


# MAIN
if __name__ == "__main__":
    root_dir = get_project_root()
    cfg = load_config(root_dir / "configs" / "config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo selezionato per la valutazione sul Test Set: {device}\n")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["pretrained_id"])
    model_types = ["static_emb", "bilstm", "frozen_bert", "parziale_bert", "finetune_bert"]

    out_dir = root_dir / cfg["paths"]["output_dir"]
    hist_dir = out_dir / "history"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    risultati_classificazione = {}
    risultati_regressione = {}
    preds_classificazione_by_model = {}  # Raccoglie le categorie predette da ciascun modello per l'error analysis
    preds_regressione_by_model = {}      # Raccoglie i punteggi continui predetti da ciascun modello per l'error analysis
    test_records_classificazione = None
    test_records_regressione = None

    #  Valutazione Subtask Classificazione
    print("==========================================================================")
    print("VALUTAZIONE SUL TEST SET - SUBTASK CLASSIFICAZIONE (6 CATEGORIE)")
    print("==========================================================================")
    for m_type in model_types:    # valutiamo tutti e 5 i modelli per il task di classificazione
        res, preds, test_rec = valuta_modello_su_test(m_type, "classification", cfg, tokenizer, device)
        risultati_classificazione[m_type] = res
        preds_classificazione_by_model[m_type] = [VALID_CATEGORIES[p] for p in preds]  # Convertiamo gli ID predetti nei nomi delle categorie
        if test_records_classificazione is None:
            test_records_classificazione = test_rec

        print(f"\n--- Modello: {m_type} (Parametri addestrabili: {res['trainable_params']:,d}) ---")
        print(f"Accuracy : {res['accuracy']:.4f} | F1-Macro (Ufficiale): {res['f1_macro']:.4f} | F1-Micro: {res['f1_micro']:.4f}")
        print("\nReport per singola categoria:")
        print(res["report_text"])

    #  Valutazione Main Task Regressione
    print("==========================================================================")
    print("VALUTAZIONE SUL TEST SET - MAIN TASK REGRESSIONE (gs_value in [0, 1])")
    print("==========================================================================")
    for m_type in model_types: # valutiamo tutti e 5 i modelli per il task di regressione
        res, preds, test_rec = valuta_modello_su_test(m_type, "regression", cfg, tokenizer, device)
        risultati_regressione[m_type] = res
        preds_regressione_by_model[m_type] = preds
        if test_records_regressione is None:
            test_records_regressione = test_rec

        print(
            f"{m_type:14} | Addestrabili: {res['trainable_params']:11,d} | "
            f"MSE: {res['mse']:.4f} | MSE Score: {res['mse_score']:.4f} | "
            f"NMSE: {res['nmse']:.4f} | NMSE Score (Ufficiale): {res['nmse_score']:.4f}"
        )

    # Tabelle riepilogative finali
    print("\n==========================================================================")
    print("TABELLA RIEPILOGATIVA FINALE (TEST SET)")
    print("==========================================================================")
    print(
        f"{'Modello':<15} | {'Addestrabili':>12} | {'Classificazione Accuracy':>24} | "
        f"{'Classificazione F1-Macro':>24} | {'Regressione MSE':>15} | {'Regressione NMSE Score':>22}"
    )
    print("-" * 127)
    for m_type in model_types:
        c = risultati_classificazione[m_type]
        r = risultati_regressione[m_type]
        print(
            f"{m_type:<15} | {c['trainable_params']:>12,d} | "
            f"{c['accuracy']:>24.4f} | {c['f1_macro']:>24.4f} | "
            f"{r['mse']:>15.4f} | {r['nmse_score']:>22.4f}"
        )

    # Generazione grafici e salvataggio report JSON
    salva_grafici_learning_curves(hist_dir, plots_dir, model_types)
    salva_matrici_confusione(risultati_classificazione, plots_dir, model_types)
    salva_grafico_confronto_modelli(risultati_classificazione, risultati_regressione, plots_dir, model_types)

    # Convertiamo gli array NumPy in liste Python prima di esportare in JSON
    serializable_risultati = {"classification": {}, "regression": {}}
    for m_type in model_types:
        classificazione_copy = dict(risultati_classificazione[m_type])
        classificazione_copy["confusion_matrix"] = classificazione_copy["confusion_matrix"].tolist()
        serializable_risultati["classification"][m_type] = classificazione_copy
        serializable_risultati["regression"][m_type] = risultati_regressione[m_type]

    risultati_json_path = out_dir / "test_results.json"
    with open(risultati_json_path, "w", encoding="utf-8") as f:
        json.dump(serializable_risultati, f, indent=2)

    # Salviamo le predizioni per singolo esempio in test_predictions.json per lo script di Analisi degli Errori
    detailed_predictions = {
        "classification": [
            {
                "id": rec["id"],
                "text": rec["text"],
                "context": rec.get("context"),
                "gs_category": rec["gs_category"],
                "predictions": {m_type: preds_classificazione_by_model[m_type][idx] for m_type in model_types},
            }
            for idx, rec in enumerate(test_records_classificazione)
        ],
        "regression": [
            {
                "id": rec["id"],
                "text": rec["text"],
                "context": rec.get("context"),
                "gs_category": rec["gs_category"],
                "gs_value": float(rec["gs_value"]),
                "predictions": {m_type: float(preds_regressione_by_model[m_type][idx]) for m_type in model_types},
            }
            for idx, rec in enumerate(test_records_regressione)
        ],
    }

    preds_json_path = out_dir / "test_predictions.json"
    with open(preds_json_path, "w", encoding="utf-8") as f:
        json.dump(detailed_predictions, f, indent=2, ensure_ascii=False)

    print(f"\nGrafici salvati in: {plots_dir}")
    print(f"Report numerico completo salvato in: {risultati_json_path}")
    print(f"Predizioni dettagliate per Error Analysis salvate in: {preds_json_path}")