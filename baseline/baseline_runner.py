import os
from tqdm import tqdm

DATA_DIR = './data/'
RUN_NO = input('Enter experiment Run No.:')
GPU_ID = input("Enter GPU No. to use:")

try:
    RUN_LOGGER = open('{}-{}-log.txt'.format(RUN_NO, GPU_ID,), 'r+')
except:
    RUN_LOGGER = open('{}-{}-log.txt'.format(RUN_NO, GPU_ID,), 'w+')

DATASET_LIST = [ os.path.join(DATA_DIR,d) for d in sorted(os.listdir(DATA_DIR)) ]

ALREADY_RUN = RUN_LOGGER.read().split('###')
TOTAL_RUNS  = [ '{}'.format(DATASET) for DATASET in DATASET_LIST ]
TO_RUN = set(TOTAL_RUNS)-set(ALREADY_RUN)

for DATASET in tqdm(TO_RUN):
    DATASET_NAME  = DATASET.replace(DATA_DIR, "")
    os.system("python exp_baseline.py {} {} {} {}".format(DATASET, DATASET_NAME, RUN_NO, GPU_ID))
    RUN_LOGGER.write('{}###'.format(DATASET))
    RUN_LOGGER.flush()
RUN_LOGGER.close()
