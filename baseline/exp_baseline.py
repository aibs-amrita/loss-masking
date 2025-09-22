import numpy as np
import json
import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import pytorch_lightning as pl
from transformers import get_polynomial_decay_schedule_with_warmup
from pytorch_lightning.callbacks import  ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader
from transformers import  AutoModel
from seqeval.metrics import f1_score, classification_report
import sys


class NER_DATAMODULE(pl.LightningDataModule):
    def __init__(self, path, batch_size,num_workers=12):
        super(NER_DATAMODULE,self).__init__()

        self.batch_size     = batch_size
        self.dataset_path   = path
        self.num_worker     = num_workers

    def train_dataloader(self):
        train_ds = torch.load('{}/train.dt'.format(self.dataset_path))
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, num_workers=self.num_worker, shuffle=True)
        return train_dl
    
    def val_dataloader(self):
        val_ds = torch.load('{}/test.dt'.format(self.dataset_path))
        val_ds = DataLoader(val_ds, batch_size=self.batch_size, num_workers=self.num_worker)
        return val_ds
    
    def test_dataloader(self):
        test_ds = torch.load('{}/test.dt'.format(self.dataset_path))
        test = DataLoader(test_ds, batch_size=self.batch_size, num_workers=self.num_worker)
        return test
    
class NER_MODEL(pl.LightningModule):
    def __init__(self, dataset_path, dataset_name, pre_model_path, epochs, batch_size, dropout=0.1, lr_warmup_percent=10,learning_rate=2e-5):
        super(NER_MODEL, self).__init__()
        
        self.dataset_path = dataset_path
        self.dataset_name = dataset_name
        

        self.learning_rate      = learning_rate
        self.batch_size         = batch_size
        self.epochs             = epochs
        self.lr_warmup_percent = lr_warmup_percent
        
        self.nertag2idx   = json.load(open('{}/tag_list.json'.format(dataset_path), 'r'))
        self.nertags2vals = list(self.nertag2idx.keys())
        self.nlabels      = len(self.nertags2vals)
        self.bert_layer = AutoModel.from_pretrained(pre_model_path)
        self.bert_drop  = nn.Dropout(p=dropout)
        self.out_layer  = nn.Linear(self.bert_layer.config.hidden_size, self.nlabels)
                    
    def forward(self, inputs, attention_mask):
        
        bert_outs = self.bert_drop(self.bert_layer(inputs, attention_mask=attention_mask)[0])
        logits = torch.argmax(self.out_layer(bert_outs), dim=2)        
        return logits
    
    def configure_optimizers(self):
        optimizer         = Adam(self.parameters(), lr=self.learning_rate)
        nsteps = (len(torch.load('{}/train.dt'.format(self.dataset_path)))/self.batch_size)*self.epochs
        lr_scheduler      = get_polynomial_decay_schedule_with_warmup(optimizer, 
                                num_training_steps=nsteps, num_warmup_steps=nsteps/self.lr_warmup_percent)
        return [optimizer], [lr_scheduler]

    def training_step(self, training_batch, batch_idx):
        sch = self.lr_schedulers()
        b_input, b_labels, b_attn = training_batch
        bert_outs = self.bert_layer(b_input, attention_mask=b_attn)[0]
        logits    = self.out_layer(bert_outs)
        loss = F.cross_entropy(logits.view(-1, self.nlabels), b_labels.view(-1).long(), ignore_index=0)
        sch.step()
        self.log('TRAIN_LOSS', loss)        
        return loss  
    
    def validation_step(self, training_batch, batch_idx):
        b_input, b_labels, b_attn = training_batch
        
        bert_outs = self.bert_layer(b_input, attention_mask=b_attn)[0]

        logits    = self.out_layer(bert_outs)
        

        loss = F.cross_entropy(logits.view(-1, self.nlabels), b_labels.view(-1).long(), ignore_index=0)
        self.log('VALIDATION_LOSS', loss)

        b_attn    = b_attn.to('cpu').numpy()
        ner       = logits.detach().cpu().numpy()
        label_ids = [list(p[i==1]) for p, i in zip(b_labels.to('cpu').numpy(), b_attn)]    #list(b_labels.to('cpu').numpy()[b_attn==1])
        self.predictions.extend([list(p[i==1]) for p, i in zip(np.argmax(ner, axis=2), b_attn)])
        self.true_labels.append(label_ids)
        
    def on_validation_epoch_start(self):
        self.predictions = []
        self.true_labels = []
    
    def on_validation_epoch_end(self):
        label__ = self.nertags2vals.copy()
        x_idx = self.nertag2idx.get('X')
        pad_idx = self.nertag2idx.get('[PAD]')
        label__[x_idx]  = 'O'
        label__[pad_idx] = 'O'
                
        pred_tags  = [[label__[p_i] for p_i in p] for p in self.predictions]
        valid_tags = [[label__[l_ii] for l_ii in l_i] for l in list(self.true_labels) for l_i in l ]
        # print(classification_report(pred_tags, valid_tags, digits=8))
        self.log('VALIDATION_F1/{}'.format(self.dataset_name), f1_score(pred_tags, valid_tags))

    def test_step(self, val_batch, batch_idx):
        
        b_input, b_labels, b_attn = val_batch
        bert_outs = self.bert_layer(b_input, attention_mask=b_attn)[0]
        logits    = self.out_layer(bert_outs)


        b_attn    = b_attn.to('cpu').numpy()
        ner       = logits.detach().cpu().numpy()
        label_ids = [list(p[i==1]) for p, i in zip(b_labels.to('cpu').numpy(), b_attn)]    #list(b_labels.to('cpu').numpy()[b_attn==1])
        self.predictions.extend([list(p[i==1]) for p, i in zip(np.argmax(ner, axis=2), b_attn)])
        self.true_labels.append(label_ids)

    def on_test_epoch_start(self):
        self.predictions = []
        self.true_labels = []
        
    def test_epoch_end(self,outs):
        label__ = self.nertags2vals.copy()
        x_idx = self.nertag2idx.get('X')
        pad_idx = self.nertag2idx.get('X')
        label__[x_idx]   = 'O'
        label__[pad_idx] = 'O'
                
        pred_tags  = [[label__[p_i] for p_i in p] for p in self.predictions]
        valid_tags = [[label__[l_ii] for l_ii in l_i] for l in list(self.true_labels) for l_i in l ]
        # print(classification_report(pred_tags, valid_tags, digits=8))
        self.log('TEST_F1/{}'.format(self.dataset_name), f1_score(pred_tags, valid_tags) )

ARGV         = sys.argv
DATASET_PATH = ARGV[1]
DATASET_NAME = ARGV[2].split('-')[0]
RUN_NO       = ARGV[3]
GPU_NO       = int(ARGV[4])
NUM_WORKER   = 20
MODEL_NAME   = 'BASELINE_{}_RUN_NO_{}'.format(DATASET_NAME, RUN_NO)

BATCH_SIZE      = 16
EPOCHS          = 30
LEARNING_RATE   = 2e-5
PRE_MODEL_PATH  = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"




MODEL       = NER_MODEL(DATASET_PATH, DATASET_NAME, PRE_MODEL_PATH, EPOCHS, BATCH_SIZE, learning_rate=LEARNING_RATE)
DATALOADER  = NER_DATAMODULE(DATASET_PATH, BATCH_SIZE,NUM_WORKER)

MODEL_CHKPT = ModelCheckpoint(dirpath='./models/{}/'.format(DATASET_NAME), filename="RUN_"+RUN_NO+"_"+MODEL_NAME+"_{epoch}_{"+DATASET_NAME+"_VALIDATION_F1:.5f}",
                              monitor='VALIDATION_F1/{}'.format(DATASET_NAME), mode='max', 
                              save_top_k=1)
LR_MONITOR  = LearningRateMonitor(logging_interval='step')
LOGGER      = TensorBoardLogger('./../logs/', name=MODEL_NAME)
TRAINER     = pl.Trainer(gpus=[GPU_NO], callbacks=[MODEL_CHKPT,LR_MONITOR], 
                         logger=LOGGER, max_epochs=EPOCHS)

TRAINER.fit(MODEL, datamodule=DATALOADER)
TRAINER.test(MODEL, datamodule=DATALOADER, ckpt_path= MODEL_CHKPT.best_model_path)
