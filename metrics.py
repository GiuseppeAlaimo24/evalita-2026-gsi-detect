
import numpy as np  
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, mean_squared_error
from dataset import VALID_CATEGORIES # Importiamo l'elenco ordinato delle 6 categorie valide dal nostro modulo dataset.py

# METRICHE PER IL SUBTASK DI CLASSIFICAZIONE 

# Parametri:
#    - y_true: tensore con gli ID reali (interi da 0 a 5)
#    - y_pred: tensore con gli ID predetti dal modello (interi da 0 a 5)
#    - target_names: nomi testuali delle 6 categorie nell'ordine corrispondente agli ID

def calcolo_classification_metrics(y_true, y_pred, target_names=VALID_CATEGORIES):
   
    # Convertiamo gli input in array NumPy di interi
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    # Indici numerici delle 6 classi 
    labels_idx = list(range(len(target_names)))
    
    # Calcolo accuracy
    acc = accuracy_score(y_true, y_pred)

    # F1-Macro: media aritmetica non pesata dell'F1 delle 6 classi.
    # È la metrica di riferimento per dataset sbilanciati perché dà lo stesso peso sia alle classi frequenti ('competence') sia a quelle rare ('sexual', 'relational').
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)   # zero_division=0 evita errori/warning se una classe rara non viene mai predetta.

    # F1-Micro: calcolata sommando i veri positivi, falsi positivi e falsi negativi prima di calcolare l'F1.
    f1_micro = f1_score(y_true, y_pred, average="micro", zero_division=0)

    # matrice di confusione
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    # report dettagliato per singola categoria come testo
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    # report dettagliato per singola categoria come dizionario
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=target_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_micro": float(f1_micro),
        "confusion_matrix": cm,
        "report_text": report_text,
        "report_dict": report_dict,
    }



# METRICHE PER IL MAIN TASK DI REGRESSIONE 

def calcolo_regression_metrics(y_true, y_pred):
   
    y_true = np.asarray(y_true, dtype=float) # Converto y_true in un array NumPy di float
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0) # Converto y_pred in un array NumPy di float e limitiamo i valori tra 0.0 e 1.0

    # Calcolo MSE e punteggio MSE (1 - MSE) per avere un valore tra 0 e 1, dove 1 indica una previsione perfetta.
    mse = mean_squared_error(y_true, y_pred) 
    mse_score = max(0.0, 1.0 - mse)


    # Normalizzazione del MSE rispetto alla varianza dei valori reali 
    var_true = np.var(y_true, ddof=0) # ddof=0 indica che stiamo calcolando la varianza di tutti i valori in y_true, non di un campione.
    
    if var_true > 0: # Se la varianza dei valori reali è maggiore di zero, calcoliamo il NMSE e il punteggio NMSE (1 / (1 + NMSE)) per avere un valore tra 0 e 1, dove 1 indica una previsione perfetta.
        nmse = mse / var_true
        nmse_score = 1.0 / (1.0 + nmse)
    else: # Se la varianza dei valori reali è zero (tutti i valori sono uguali), non possiamo calcolare il NMSE perché la divisione per zero non è definita. In questo caso, impostiamo NMSE e il punteggio NMSE a NaN.
        nmse = float("nan")
        nmse_score = float("nan")

    return {
        "mse": float(mse),
        "mse_score": float(mse_score),
        "nmse": float(nmse),
        "nmse_score": float(nmse_score),
    }