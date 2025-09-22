import numpy as np
import os
import json
import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import pytorch_lightning as pl
from transformers import get_polynomial_decay_schedule_with_warmup, get_constant_schedule_with_warmup
from pytorch_lightning.callbacks import  ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, TensorDataset
from transformers import  AutoModel
from seqeval.metrics import f1_score, classification_report
import sys

torch.serialization.add_safe_globals([TensorDataset])
torch.serialization.safe_globals([TensorDataset])

class NER_DatasetModule(pl.LightningDataModule):
    def __init__(self, data_path, dataset_list, eval_paths, test_paths ,batch_size,):
        super(NER_DatasetModule,self).__init__()

        self.batch_size     = batch_size
        self.data_path      = data_path
        self.dataset_list   = dataset_list
        self.eval_paths     = eval_paths
        self.test_paths     = test_paths

    def train_dataloader(self):
        train_ds = torch.load('{}/data/train.pth'.format(self.data_path))
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, num_workers=20, shuffle=True)
        return train_dl
    
    def val_dataloader(self):
        val_loaders = [ DataLoader(torch.load(dpath), batch_size=self.batch_size, num_workers=20) 
                        for dpath in self.eval_paths ]
        return val_loaders 
    
    def test_dataloader(self):
        test_loaders = [ DataLoader(torch.load(dpath), batch_size=self.batch_size, num_workers=20) 
                        for dpath in self.test_paths ]
        return test_loaders

class NER_Model(pl.LightningModule):
    def __init__(self, model_path, data_path, dataset_list ,batch_size,epochs=30,learning_rate=2e-5, enable_masking_train=True, enable_masking_test=True, model_name='default') -> None:
        super(NER_Model,self).__init__()

        self.learning_rate  = learning_rate
        self.dropout        = 0.3
        self.batch_size     = batch_size
        self.epochs         = epochs
        self.data_path      = data_path
        self.nertag2idx     = json.load(open('{}/data/gtsp.json'.format(self.data_path), 'r'))
        self.nertag2val     = list(self.nertag2idx.keys())
        self.nlabels        = len(self.nertag2val)
        self.dataset_list   = dataset_list
        self.enable_masking_train = enable_masking_train 
        self.enable_masking_test  = enable_masking_test
        self.bert_layer = AutoModel.from_pretrained(model_path)
        self.out_layer  = nn.Linear(self.bert_layer.config.hidden_size, self.nlabels)
        self.bert_layer.train()
        self.best_f1     = {}
        self.best_overall_f1  = 0
        self.model_name  = model_name

    def forward(self, inputs, attention_mask):
        bert_outs = self.bert_layer(inputs, attention_mask)[0]
        logits    = self.out_layer(bert_outs)
        return logits

    def configure_optimizers(self):
        optimizer         = Adam(self.parameters(), lr=self.learning_rate)
        nsteps            = len(torch.load('{}/data/train.pth'.format(self.data_path)))
        lr_scheduler      = get_polynomial_decay_schedule_with_warmup(optimizer, 
                                num_training_steps= (nsteps/self.batch_size)*self.epochs, num_warmup_steps=(nsteps/self.batch_size)*self.epochs/10)

        # lr_scheduler      = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=2)

        return [optimizer], [lr_scheduler]

    def training_step(self, training_batch, batch_idx):
        sch = self.lr_schedulers()

        b_input, b_label, b_attn, b_ltsp = training_batch
        bert_outs = F.dropout(self.bert_layer(b_input, b_attn)[0],p=self.dropout )
        logits    = self.out_layer(bert_outs)

        if self.enable_masking_train:
            with torch.no_grad():
                for i in range(len(b_ltsp)):
                    logits[i].index_fill_(1, b_ltsp[i][b_ltsp[i]>0].long(), torch.tensor(-9.999))

        loss = F.cross_entropy(logits.view(-1, self.nlabels), b_label.view(-1).long(), ignore_index=0)
        sch.step()
        self.log("TRAIN_LOSS", loss)
        return loss

    def on_validation_epoch_start(self):
        
        dname    = [ name.split('_')[0].split('-')[0] for name in sorted(self.dataset_list) ]
        self.pred_labels = []
        self.true_labels = []
        for _, __ in enumerate(dname):
            self.pred_labels.append([])
            self.true_labels.append([])

    def validation_step(self, validation_batch, batch_idx, dataloader_idx=0):

        b_input, b_label, b_attn, b_ltsp = validation_batch
        bert_outs = self.bert_layer(b_input, b_attn)[0]
        logits    = self.out_layer(bert_outs)
        if self.enable_masking_test:
            with torch.no_grad():
                for i in range(len(b_ltsp)):
                    #loss masking 
                    logits[i].index_fill_(1, b_ltsp[i][b_ltsp[i]>0].long(), torch.tensor(-9.999))
        loss = F.cross_entropy(logits.view(-1, self.nlabels), b_label.view(-1).long(), ignore_index=0)
        self.log('VALIDATION_LOSS', loss)

        b_attn     = b_attn.to('cpu').numpy()
        b_true_labels = [list(p[i==1]) for p, i in zip(b_label.to('cpu').numpy(), b_attn)]
        b_pred_labels = [list(p[i==1]) for p,i in zip(np.argmax(logits.detach().cpu().numpy(), axis=2), b_attn)]

        self.pred_labels[dataloader_idx].extend(b_pred_labels)
        self.true_labels[dataloader_idx].append(b_true_labels)

    def on_validation_epoch_end(self) -> None:
        label__ = self.nertag2val.copy()
        x_idx   = self.nertag2idx.get('X')
        pad_idx = self.nertag2idx.get('[PAD]')

        label__[x_idx]   = 'O'
        label__[pad_idx] = 'O'

        tmp_overall_f1 = 0
        for idx, dataset in enumerate(self.dataset_list):
            pred_tags  = [[label__[p_i] for p_i in p] for p in self.pred_labels[idx]]
            valid_tags = [[label__[l_ii] for l_ii in l_i] for l in list(self.true_labels[idx]) for l_i in l ]
            fscore = f1_score(pred_tags, valid_tags)
            self.log('VALIDATION_F1/{}'.format(dataset), fscore)
            if self.best_f1.get(dataset, 0) < fscore:
                self.best_f1[dataset] = fscore
            tmp_overall_f1 += fscore
        self.best_overall_f1 = tmp_overall_f1/len(self.dataset_list)
        self.log('VALIDATION_F1/BEST_OVERALL_F1', self.best_overall_f1)


    def on_test_epoch_start(self):
        dname    = [ name.split('_')[0].split('-')[0] for name in self.dataset_list ]
        self.pred_labels = []
        self.true_labels = []
        for _, __ in enumerate(dname):
            self.pred_labels.append([])
            self.true_labels.append([])

    def test_step(self, validation_batch, batch_idx, dataloader_idx=0):

        b_input, b_label, b_attn, b_ltsp = validation_batch
        bert_outs = self.bert_layer(b_input, b_attn)[0]
        logits    = self.out_layer(bert_outs)
        if self.enable_masking_test:
            with torch.no_grad():
                for i in range(len(b_ltsp)):
                    #loss masking 
                    logits[i].index_fill_(1, b_ltsp[i][b_ltsp[i]>0].long(), torch.tensor(-9.999))
        loss = F.cross_entropy(logits.view(-1, self.nlabels), b_label.view(-1).long(), ignore_index=0)
        self.log('TEST_LOSS', loss)

        b_attn     = b_attn.to('cpu').numpy()
        b_true_labels = [list(p[i==1]) for p, i in zip(b_label.to('cpu').numpy(), b_attn)]
        b_pred_labels = [list(p[i==1]) for p,i in zip(np.argmax(logits.detach().cpu().numpy(), axis=2), b_attn)]

        self.pred_labels[dataloader_idx].extend(b_pred_labels)
        self.true_labels[dataloader_idx].append(b_true_labels)

    def on_test_epoch_end(self):
        label__ = self.nertag2val.copy()
        x_idx   = self.nertag2idx.get('X')
        pad_idx = self.nertag2idx.get('[PAD]')

        label__[x_idx]   = 'O'
        label__[pad_idx] = 'O'

        for idx, dataset in enumerate(self.dataset_list):
            pred_tags  = [[label__[p_i] for p_i in p] for p in self.pred_labels[idx]]
            valid_tags = [[label__[l_ii] for l_ii in l_i] for l in list(self.true_labels[idx]) for l_i in l ]
            fscore = f1_score(pred_tags, valid_tags)
            self.log('TEST_F1/{}'.format(dataset), fscore)
            if self.best_f1.get(dataset, 0) < fscore:
                self.best_f1[dataset] = fscore
            # print(dataset, " : ", f1_score(pred_tags, valid_tags))
    def on_fit_end(self) -> None:
        json.dump(self.best_f1, open('./best_f1.json', 'w'), indent=4)
        return None



BATCH_SIZE        = 16
EPOCHS            = 60
LEARNING_RATE     = 2e-5

RUN_NO            = int(input("Enter run no:"))
GPU_NO            = int(input('Enter GPU no.:'))
print("Available data directories:")
data_dirs = [d for d in os.listdir('./data') if os.path.isdir(os.path.join('./data', d))]
for idx, d in enumerate(data_dirs):
    print(f"{idx}: {d}")
selected_idx = int(input("Select data directory by index: "))
DATA_PATH = './data/' + data_dirs[selected_idx]
USE_LOSS_MASKING_TRAIN  = True
USE_LOSS_MASKING_TEST   = True

MODEL_NAME        = data_dirs[selected_idx] + str(RUN_NO)
MODEL_PATH        = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"

DATASET_LIST      = [ d.replace("-IOB","").replace("_test.pth", "") for d in os.listdir(os.path.join(DATA_PATH, 'data', 'test')) ]
DATASET_EVAL_PATH = [ os.path.join(DATA_PATH, 'data', 'test', d) for d in os.listdir(os.path.join(DATA_PATH, 'data', 'test')) ]
DATASET_TEST_PATH = [ os.path.join(DATA_PATH, 'data', 'test', d) for d in os.listdir(os.path.join(DATA_PATH, 'data', 'test')) ]

MODEL = NER_Model(MODEL_PATH, DATA_PATH, DATASET_LIST, BATCH_SIZE, EPOCHS, LEARNING_RATE, USE_LOSS_MASKING_TRAIN,USE_LOSS_MASKING_TEST, MODEL_NAME+"_RUN_NO_{}".format(RUN_NO))

EVAL_DIR      = '{}/data/test/'.format(DATA_PATH)

MODEL_CKPT = [ ModelCheckpoint(dirpath='./models/{}/{}/'.format(MODEL_NAME,dataset), 
                               filename="RUN_NO_" + str(RUN_NO) + "_{" + dataset +"_VALIDATION_F1:.5f}_{epoch}",
                               monitor= 'VALIDATION_F1/{}'.format(dataset), mode='max', save_top_k=1) for dataset in DATASET_LIST
            ] + [ModelCheckpoint(dirpath='./models/overall{}/'.format(RUN_NO), save_last=True, monitor="VALIDATION_F1/BEST_OVERALL_F1", save_top_k=1, mode='max')]

FAIL_SAFE_CKPT = ModelCheckpoint(dirpath='./models/{}/'.format(RUN_NO), save_last=True)

LR_MONITOR  = LearningRateMonitor(logging_interval='step')
LOGGER      = TensorBoardLogger('./../logs-NC/', name=MODEL_NAME+"_RUN_NO_{}".format(RUN_NO))
TRAINER     = pl.Trainer(devices=[GPU_NO], accelerator="gpu", 
                        #  reload_dataloaders_every_n_epochs=1,
                         callbacks= [FAIL_SAFE_CKPT,*MODEL_CKPT, LR_MONITOR],
                         logger=LOGGER, max_epochs=EPOCHS,)
DATALOADER       = NER_DatasetModule(DATA_PATH, DATASET_LIST, DATASET_EVAL_PATH, DATASET_TEST_PATH, BATCH_SIZE, )

TRAINER.fit(MODEL, datamodule=DATALOADER)
