
import torch                        
import torch.nn as nn               
from transformers import AutoModel  
from dataset import DEFAULT_MODEL_ID, VALID_CATEGORIES  # default model id è "dbmdz/bert-base-italian-cased"

# funzione che Calcola il numero totale di parametri del modello e quanti di questi sono effettivamente addestrabili
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) # requires_grad indica se il parametro è addestrabile o meno
    return total_params, trainable_params


# modello 1: embedding statici congelati + Mean Pooling
class StaticEmbeddingModel(nn.Module):

    def __init__(
        self, # self è l'istanza della classe
        pretrained_id=DEFAULT_MODEL_ID, # default model id è "dbmdz/bert-base-italian-cased"
        task="classification",
        num_classes=len(VALID_CATEGORIES),
        dropout=0.4,
    ):
        super().__init__() # chiama il costruttore della classe base nn.Module
        self.task = task  # serve per distinguere tra classificazione e regressione nel forward pass

        # Carichiamo il modello pre-addestrato per estrarre la sola matrice degli embedding (word_embeddings) e la sua dimensione nascosta (768 per BERT-base)
        base_model = AutoModel.from_pretrained(pretrained_id)
        hidden_size = base_model.config.hidden_size  

        # Estraiamo lo strato di embedding dal modello pre-addestrato e congeliamo tutti i suoi pesi (requires_grad=False) per non alterare i vettori sui pochi esempi del dev_set
        self.embedding = base_model.embeddings.word_embeddings
        for param in self.embedding.parameters():
            param.requires_grad = False

        # Liberiamo la memoria del resto dell'encoder non utilizzato perchè non ci serve
        del base_model

        # Dropout prima del layer lineare finale
        self.dropout = nn.Dropout(dropout)

        # Testa lineare: 6 uscite per la classificazione, 1 uscita continua per la regressione
        out_dim = num_classes if task == "classification" else 1  # num_classes è 6 per la classificazione
        self.head = nn.Linear(hidden_size, out_dim) # testa lineare finale che proietta la rappresentazione media dei token in uno spazio di dimensione out_dim (6 per classificazione, 1 per regressione)

    # Forward pass che calcola la rappresentazione media dei token e la passa attraverso il layer lineare finale
    def forward(self, input_ids, attention_mask=None, token_type_ids=None): # input_ids è la sequenza di token convertita in ID, token_type_ids serve per distinguere segmenti di testo 
        
        embeds = self.embedding(input_ids)  # Estraiamo gli embedding statici per ogni token

        if attention_mask is not None:  # se è fornita una maschera di attenzione, calcoliamo la media pesata degli embedding dei token validi (non [PAD]) per ottenere una rappresentazione media della frase
           
            mask = attention_mask.unsqueeze(-1).float() #  in questo modo la maschera ha la stessa forma degli embedding con 1 per i token validi e 0 per i token [PAD]
            sum_embeds_validi = (embeds * mask).sum(dim=1)  # Moltiplichiamo gli embedding per la maschera e sommiamo lungo la dimensione dei token per ottenere la somma degli embedding validi
            lengths = mask.sum(dim=1).clamp(min=1e-9) # Contiamo il numero di token validi per ogni frase e applichiamo clamp per evitare divisione per zero
            pooled = sum_embeds_validi / lengths # Calcoliamo la media degli embedding validi dividendo la somma per il numero di token validi
        
        else:
            pooled = embeds.mean(dim=1) # Se non è fornita una maschera di attenzione, calcoliamo la media semplice degli embedding lungo la dimensione dei token

        # Applichiamo Dropout e proiezione lineare
        logits = self.head(self.dropout(pooled))

        # Se il task è di regressione
        if self.task == "regression":
            return torch.sigmoid(logits).squeeze(-1) # applichiamo la funzione sigmoide per ottenere le predizioni nell'intervallo [0, 1] e rimuoviamo l'ultima dimensione con squeeze(-1)
        
        return logits # Se il task è di classificazione, restituiamo i logits 



# Modello 2: embedding statici congelati + BiLSTM (lstm bidirezionale) + Mean Pooling pesato
class BiLSTMGSIModel(nn.Module):

    def __init__(
        self,
        pretrained_id=DEFAULT_MODEL_ID,
        task="classification",
        num_classes=len(VALID_CATEGORIES),
        hidden_dim=128,
        dropout=0.4,
    ):
        super().__init__()
        self.task = task  # serve per distinguere tra classificazione e regressione nel forward pass

        # Carichiamo il modello pre-addestrato per estrarre la matrice degli embedding pre-addestrati 
        base_model = AutoModel.from_pretrained(pretrained_id)
        emb_dim = base_model.config.hidden_size  # dimensione degli embedding in ingresso (768 per BERT-base)

        # Estraiamo lo strato di embedding dal modello pre-addestrato e congeliamo tutti i suoi pesi (requires_grad=False) per non alterare i vettori sui pochi esempi del dev_set
        self.embedding = base_model.embeddings.word_embeddings
        for param in self.embedding.parameters():
            param.requires_grad = False
        del base_model  # liberiamo la memoria del resto dell'encoder non utilizzato

        
        # Strato ricorrente bidirezionale per catturare l'ordine sequenziale e il contesto locale
        self.bilstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)
        
        # Testa lineare: 6 uscite per la classificazione, 1 uscita continua per la regressione
        out_dim = num_classes if task == "classification" else 1
        self.head = nn.Linear(hidden_dim * 2, out_dim)  # La dimensione in uscita della BiLSTM è hidden_dim * 2 perché concatena direzione forward e backward

    # Forward pass che calcola la rappresentazione media dei token e la passa attraverso il layer lineare finale
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        embeds = self.embedding(input_ids)  # estraiamo i embedding statici dei subword token
        lstm_out, _ = self.bilstm(embeds)   # calcoliamo gli stati nascosti bidirezionali per ogni posizione

        if attention_mask is not None:  # se è fornita una maschera di attenzione, calcoliamo la media pesata degli embedding dei token validi (non [PAD])
            mask = attention_mask.unsqueeze(-1).float()  # applichiamo la maschera: 1 per i token validi, 0 per i token [PAD]
            sum_embeds_validi = (lstm_out * mask).sum(dim=1)  # sommiamo solo gli stati nascosti dei token validi
            lengths = mask.sum(dim=1).clamp(min=1e-9)  # contiamo i token validi evitando divisioni per zero con clamp
            pooled = sum_embeds_validi / lengths  # media pesata lungo la sequenza
       
        else: # Se non è fornita una maschera di attenzione
            pooled = lstm_out.mean(dim=1) # calcoliamo la media semplice degli stati nascosti della BiLSTM lungo la dimensione dei token

        # Applichiamo Dropout e proiezione lineare
        logits = self.head(self.dropout(pooled))

        if self.task == "regression":
            return torch.sigmoid(logits).squeeze(-1)  # applichiamo la funzione sigmoide per ottenere le predizioni nell'intervallo [0, 1] 
        return logits


    

# Modelli 3 4 5,  ENCODER TRANSFORMER (FROZEN ENCODER, PARZIALE FINE-TUNING E FULL FINE-TUNING)
class TransformerGSIModel(nn.Module):

    def __init__(
        self,
        pretrained_id=DEFAULT_MODEL_ID,
        task="classification",
        num_classes=len(VALID_CATEGORIES),
        dropout=0.4,
        freeze_encoder=False, # se True, l'encoder Transformer viene congelato e non aggiornato durante il training; se False, l'encoder viene addestrato insieme alla testa lineare
        unfreeze_layers=None,     # sblocca solo gli ultimi k blocchi Transformer (fine tuning parziale)
        pooling="mean",           # strategia di aggregazione: 'mean' (pesato su attention_mask) oppure 'cls'
    
    ):
        
        super().__init__() 
        self.task = task        # serve per distinguere tra classificazione e regressione nel forward pass
        self.freeze_encoder = freeze_encoder
        self.unfreeze_layers = unfreeze_layers 
        self.pooling = pooling

        # Carichiamo il Transformer pre-addestrato per l'italiano
        self.encoder = AutoModel.from_pretrained(pretrained_id) # pretrained_id è "dbmdz/bert-base-italian-cased" 
        hidden_size = self.encoder.config.hidden_size  # dimesnione nascosta dell'encoder (768 per BERT-base)

        # Se self.freeze_encoder è True, congeliamo tutti i pesi dell'encoder Transformer
        if self.freeze_encoder:
            for param in self.encoder.parameters(): 
                param.requires_grad = False   # serve a congelare i pesi dell'encoder Transformer per evitare che vengano aggiornati durante il training, utile quando si ha un dataset piccolo e si vuole evitare l'overfitting
        
        elif self.unfreeze_layers is not None and self.unfreeze_layers > 0:
            # Fine-tuning parziale: congeliamo prima l'intero encoder e sblocchiamo solo gli ultimi k strati
            for param in self.encoder.parameters():
                param.requires_grad = False
            for layer in self.encoder.encoder.layer[-self.unfreeze_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True # consento aggiornamento pesi degli ultimi strati


        # Layer di Dropout e proiezione lineare finale
        self.dropout = nn.Dropout(dropout)
        out_dim = num_classes if task == "classification" else 1 # out dim è 6 per la classificazione e 1 per la regressione
        self.head = nn.Linear(hidden_size, out_dim) # testa lineare finale che proietta gli stati contestuali in uno spazio di dimensione out_dim (6 per classificazione, 1 per regressione)

     # metodo che serve a gestire il comportamento del modello durante il training e la valutazione, in particolare per congelare l'encoder se freeze_encoder è True e addestrare solo la testa lineare
    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder: # Se l'encoder è completamente congelato, lo manteniamo in modalità eval() per disattivare il dropou
            self.encoder.eval() 
        elif self.unfreeze_layers is not None and self.unfreeze_layers > 0: # Nel fine-tuning parziale impostiamo prima tutto l'encoder in eval() per bloccare il dropout nei layer congelati...
            self.encoder.eval()
            for layer in self.encoder.encoder.layer[-self.unfreeze_layers:]: # riattiviamo la modalità train(mode) esclusivamente sugli ultimi k blocchi Transformer sbloccati
                layer.train(mode)
        return self

    # Forward pass che calcola gli stati contestuali (Mean Pooling o [CLS]) e li passa alla testa lineare
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        # Passaggio nell'encoder Transformer 
        if self.freeze_encoder:
            with torch.no_grad(): # se l'encoder è congelato, non calcoliamo i gradienti
                outputs = self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
        else: # se l'encoder non è congelato, calcoliamo i gradienti per aggiornare i pesi durante il training
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

        # estraiamo stati nascosti contestuali di tutti i token:
        sequence_output = outputs.last_hidden_state

        if self.pooling == "mean" and attention_mask is not None: #  Se la strategia di pooling è mean
            
            mask = attention_mask.unsqueeze(-1).float()  # applichiamo la maschera: 1 per i token validi, 0 per i token [PAD]
            sum_embeds_validi = (sequence_output * mask).sum(dim=1)  # sommiamo solo i vettori contestuali dei token validi
            lengths = mask.sum(dim=1).clamp(min=1e-9)  # calcola il numero di token validi per frase (clamp evita divisione per zero)
            pooled = sum_embeds_validi / lengths  # rappresentazione media della frase pesata sui token validi 
        
        else: # Se la strategia di pooling è 'cls' usiamo la rappresentazione del token speciale [CLS]
            pooled = sequence_output[:, 0, :]  # estraiamo la rappresentazione del solo token speciale [CLS]

        # Applichiamo Dropout e proiezione lineare
        logits = self.head(self.dropout(pooled))

        # Se il task è di regressione 
        if self.task == "regression":
            return torch.sigmoid(logits).squeeze(-1) # applichiamo la funzione sigmoide per ottenere le predizioni nell'intervallo [0, 1] e rimuoviamo l'ultima dimensione con squeeze(-1)
        
        return logits # Se il task è di classificazione, restituiamo i logits


# Funzione che costruisce il modello in base al tipo scelto
    #Restituisce il modello corripondente al nome scelto dal parametro model_type. I modelli disponibili sono:
    # 1) 'static_emb'    : Baseline ad embedding statici congelati + Mean Pooling
    # 2) 'bilstm'        : Baseline con embedding statici congelati + BiLSTM + Mean Pooling
    # 3) 'frozen_bert'   : Encoder BERT italiano congelato + testa lineare
    # 4) 'parziale_bert' : Fine-tuning parziale degli ultimi k blocchi Transformer + testa lineare
    # 5) 'finetune_bert' : Fine-Tuning completo dell'encoder BERT italiano  (addestramento di tutto l'encoder non sono degli ultimi blocchi)
    
def build_model(
    model_type,
    pretrained_id=DEFAULT_MODEL_ID,
    task="classification",
    num_classes=len(VALID_CATEGORIES),
    dropout=0.4,
    pooling="mean",
    unfreeze_layers=3,
    bilstm_hidden=128,
):
    if model_type == "static_emb":
        return StaticEmbeddingModel(pretrained_id, task=task, num_classes=num_classes, dropout=dropout)
    elif model_type == "bilstm":
        return BiLSTMGSIModel(
            pretrained_id, task=task, num_classes=num_classes, hidden_dim=bilstm_hidden, dropout=dropout
        )
    elif model_type == "frozen_bert":
        return TransformerGSIModel(
            pretrained_id, task=task, num_classes=num_classes, dropout=dropout, freeze_encoder=True, pooling=pooling
        )
    elif model_type == "parziale_bert":
        return TransformerGSIModel(
            pretrained_id,
            task=task,
            num_classes=num_classes,
            dropout=dropout,
            freeze_encoder=False,
            unfreeze_layers=unfreeze_layers,
            pooling=pooling,
        )
    elif model_type == "finetune_bert":
        return TransformerGSIModel(
            pretrained_id,
            task=task,
            num_classes=num_classes,
            dropout=dropout,
            freeze_encoder=False,
            unfreeze_layers=None,
            pooling=pooling,
        )
    else:
        raise ValueError(
            f"model_type '{model_type}' non riconosciuto. Usa: static_emb, bilstm, frozen_bert, parziale_bert, finetune_bert."
        )