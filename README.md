# DeepLysin
DeepLysin, easy and fast digging lysin from phages and prophages, if you need to download DeepLysin, please contact Email: small.runze@gmail.com

# Pipeline (Linux only, Internet)
![DeepLysin](https://github.com/user-attachments/assets/41341e0c-5d89-447c-8ea5-55c1480a6a71)

# Requests
Python version
```
Python 3.8

# Try another channel maybe fast
-i https://pypi.tuna.tsinghua.edu.cn/simple (pip)
-c https://pypi.tuna.tsinghua.edu.cn/simple (conda)
```

Independent env:
```
signalp6 (fast)
DeepTMHMM (pybiolib, version==1.0.24)
```

Conda env:
```
prokka==1.14.6
phispy==4.2.21
phanotate==1.5.0
cd-hit==4.8.1
hmmer==3.3.2
run-dbcan
```

Python pip install:
```
argparse
pathlib
pandas
numpy==1.24.4
biopython==1.79
joblib
scikit-learn
xgboost
```


## Step 1: Lysins_finder: Find putative lysins
### Install the software
```
# install env (recommend Python 3.8)
conda env create -f deeplysin.yaml

# activate env
source activate deeplysin
```

***If your perl version is not 5.22***, please install perl=5.22
```
# activate env
source activate deeplysin

# install perl 5.22
conda install -c anaconda perl=5.22
```

***If you don't have SignalP 6.0 (fast)***, please download from https://services.healthtech.dtu.dk/services/SignalP-6.0/
```
# activate env
source activate deeplysin

# unzip 
tar zxvf signalp-6.0g.fast.tar.gz
cd signalp6_fast/

# pip install
pip install signalp-6-package/
# if build dependency failure
pip install signalp-6-package/ --no-build-isolation

# move distilled_model_signalp6.pt
cp /home/.../signalp6_fast/signalp-6-package/models/distilled_model_signalp6.pt /home/.../miniconda3/envs/deeplysin/lib/python3.8/site-packages/signalp/model_weights/

# test
signalp6 --help
```

***Install DeepTMHMM***
```
# activate env
source activate deeplysin

# install
pip3 install -U pybiolib==1.0.24
```

### Find putative lysins
And then, run ```lysins_finder.py```:
```
# activate env
source activate deeplysin

# run
python lysins_finder.py
  -p /.../input_path/                               # genome sequence path, genome fasta file suffix is '.fna'
  -t Viruses (for phages or prophages)              # prokka kingdom type; Viruses (for phages or prophages)
  -c 0.95                                           # cdhit cluster cutoff
  -hd ./db/hmm/lysin_reported.hmm                   # hmmer database path
  -rl ./db/hmm/lysin_reported.txt                   # reported lysin domain ID table('.txt' file, hmmer)
  -wkdir ./test/                                    # work directory
  -ml 10000                                         # lower proteins molecular weight
  -mu 50000                                         # upper proteins molecular weight
  -hde ./db/hmm/lysin_reported_EAD.hmm              # EAD hmmer database path('.hmm' file)
  -rle ./db/hmm/lysin_reported_EAD.txt              # reported lysin EAD domain ID table('.txt' file, hmmer)
  -bp B                                             # 'B' for bacteria, 'P' for phage
  -r ./ref.fasta                                    # reported lysin reference fasta (optional parammeter, comparative similarity with known reported sequences)
```

## Step 2: DeepLysin bactericidal activity scoring

### Usage
#### A.Basic usage
##### 1. Training
**Step 1: random sample**
```
usage: Sample_selection.py [-h] -a ALL_FA [-tr TRAIN] [-te TEST]
                           [-p PART_SAMPLE] -num NUMBER -s SEED
Sample fasta file
optional arguments:
  -h, --help            show this help message and exit
  -a ALL_FA, --all_fa ALL_FA
                        All the fasta dataset for your study
  -tr TRAIN, --train TRAIN
                        Training dataset
  -te TEST, --test TEST
                        Testing dataset
  -p PART_SAMPLE, --part_sample PART_SAMPLE
                        Part of all datasets that you can sample randomly
  -num NUMBER, --number NUMBER
                        Dataset size(number) for training dataset,remain for
                        testing dataset.Or for part dataset
  -s SEED, --seed SEED  Random seed
  
# Example for devide training set and testing set
## For positive sample
python3 Sample_selection.py -a ./datasets/pos_lysin.fa -tr ./datasets/pos_train_lysin.fa -te ./datasets/pos_test_lysin.fa -n 2100 -s 12345
## For negative sample
python3 Sample_selection.py -a ./datasets/neg_lysin.fa -tr ./datasets/neg_train_lysin.fa -te ./datasets/neg_test_lysin.fa -n 2051 -s 12345
## Make training set and testing set
cd datasets
cat pos_train_lysin.fa neg_train_lysin.fa > train_lysin.fa
cat pos_test_lysin.fa neg_test_lysin.fa > test_lysin.fa


# Example to make part dataset
python3 Sample_selection.py -a ./datasets/pos_lysin.fa -p ./datasets/part.fa -n 500 -s 12345
```

**Step 2: training model**
```
usage: Usage Tip;
Classifier training
optional arguments:
  -h, --help            show this help message and exit
  --file FILE, -f FILE  input file(.fasta)
  --pos_num POS_NUM, -p POS_NUM
                        positive sample number
  --neg_num NEG_NUM, -n NEG_NUM
                        negative sample number
  --model_path MODEL_PATH, -m MODEL_PATH
                        Model path


# Example
## Make model fold to save model
mkdir Models
## Training
python3 Train.py -f ./datasets/train_lysin.fa -p 2100 -n 2051 -m ./Models/ 
```

##### 2. Testing
```
usage: Usage Tip;
Prediction
optional arguments:
  -h, --help            show this help message and exit
  --file FILE, -f FILE  input test file(.fasta)
  --out OUT, -o OUT     Output path and filename
  --pos_train_num POS_TRAIN_NUM, -pr POS_TRAIN_NUM
                        Train positive sample number
  --neg_train_num NEG_TRAIN_NUM, -nr NEG_TRAIN_NUM
                        Train negative sample number
  --pos_test_num POS_TEST_NUM, -pe POS_TEST_NUM
                        Test positive sample number
  --neg_test_num NEG_TEST_NUM, -ne NEG_TEST_NUM
                        Test negative sample number
  --model_path MODEL_PATH, -m MODEL_PATH
                        Model path


# Example
python3 Predict.py -f ./datasets/test_lysin.fa -o data.csv -pr 2100 -nr 2051 -pe 900 -ne 879 -m ./Models/
```

##### 3. Prediction
```
# Example
python3 Predict.py -f ./datasets/target_lysin.fa -o data.csv -m ./Models/
```

#### B.Custom usage
##### 1. Training
**Step 1: random sample**
```
usage: Sample_selection.py [-h] -a ALL_FA [-tr TRAIN] [-te TEST]
                           [-p PART_SAMPLE] -num NUMBER -s SEED
Sample fasta file
optional arguments:
  -h, --help            show this help message and exit
  -a ALL_FA, --all_fa ALL_FA
                        All the fasta dataset for your study
  -tr TRAIN, --train TRAIN
                        Training dataset
  -te TEST, --test TEST
                        Testing dataset
  -p PART_SAMPLE, --part_sample PART_SAMPLE
                        Part of all datasets that you can sample randomly
  -num NUMBER, --number NUMBER
                        Dataset size(number) for training dataset,remain for
                        testing dataset.Or for part dataset
  -s SEED, --seed SEED  Random seed
  
# Example for devide training set and testing set
## For positive sample
python3 Sample_selection.py -a ./datasets/pos_lysin.fa -tr ./datasets/pos_train_lysin.fa -te ./datasets/pos_test_lysin.fa -n 2100 -s 12345
## For negative sample
python3 Sample_selection.py -a ./datasets/neg_lysin.fa -tr ./datasets/neg_train_lysin.fa -te ./datasets/neg_test_lysin.fa -n 2051 -s 12345
## Make training set and testing set
cd datasets
cat pos_train_lysin.fa neg_train_lysin.fa > train_lysin.fa
cat pos_test_lysin.fa neg_test_lysin.fa > test_lysin.fa


# Example to make part dataset
python3 Sample_selection.py -a ./datasets/pos_lysin.fa -p ./datasets/part.fa -n 500 -s 12345
```

**Step 2: training model**
```
usage: Usage Tip;
Classifier training
optional arguments:
  -h, --help            show this help message and exit
  --file FILE, -f FILE  input file(.fasta)
  --pos_num POS_NUM, -p POS_NUM
                        positive sample number
  --neg_num NEG_NUM, -n NEG_NUM
                        negative sample number
  --model_path MODEL_PATH, -m MODEL_PATH
                        Model path
  --model_list MODEL_LIST [MODEL_LIST ...]
                        <Required> Base model
  --feature_list FEATURE_LIST [FEATURE_LIST ...]
                        <Required> Base feature



# Example
## Make model fold to save model
mkdir Models
## Training
python3 Train_costom.py -f ./datasets/train_lysin.fa -p 2100 -n 2051 -m ./Model/ --model_list ANN_clf XGB_clf --feature_list AAE AAI
```
##### Model type
| Model    |     Param     |
|----------|:-------------:|
| Extremely randomized trees |  ERT_clf |
| Logistic regression |    LR_clf   |
| Artificial neural network | ANN_clf |
| Extreme gradient boosting | XGB_clf |
| K-nearest neighbor | KNN_clf |

##### Feature type
| Feature    |     Param     |
|----------|:-------------:|
| Amino acid index |  AAI |
| In grouped amino acid composition |  GAAC  |
| Composition–transition–distribution | CTD |
| Amino acid entropy | AAE |
| Amino acid composition | AAC |
| Binary Profile-Based feature | BPNC |


##### 2. Testing
```
usage: Usage Tip;
Prediction
optional arguments:
  -h, --help            show this help message and exit
  --file FILE, -f FILE  input test file(.fasta)
  --out OUT, -o OUT     Output path and filename
  --pos_train_num POS_TRAIN_NUM, -pr POS_TRAIN_NUM
                        Train positive sample number
  --neg_train_num NEG_TRAIN_NUM, -nr NEG_TRAIN_NUM
                        Train negative sample number
  --pos_test_num POS_TEST_NUM, -pe POS_TEST_NUM
                        Test positive sample number
  --neg_test_num NEG_TEST_NUM, -ne NEG_TEST_NUM
                        Test negative sample number
  --model_path MODEL_PATH, -m MODEL_PATH
                        Model path
  --feature_model FEATURE_MODEL [FEATURE_MODEL ...]
                        <Required> Base feature model


# Example
python3 Predict_costom.py -f ./datasets/test_lysin.fa -o data.csv -pr 2100 -nr 2051 -pe 900 -ne 879 -m ./Models/ --feature_model AAE_ERT AAI_XGB BPNC_ANN CTD_LR DPC_ANN DPC_KNN GTPC_ANN GTPC_XGB
```
```--feature_model``` ***is the combination of models and features, please see model type and feature type***

##### 3. Prediction
```
# Example
python3 Predict_costom.py -f ./datasets/target_lysin.fa -o data.csv -m ./Models/ --feature_model AAE_ERT AAI_XGB BPNC_ANN CTD_LR DPC_ANN DPC_KNN GTPC_ANN GTPC_XGB
```
```--feature_model``` ***is the combination of models and features, please see model type and feature type***

# Tips
## 1. 'subprocess' error
If an error occurs:
```
from subprocess import _args_from_interpreter_flags
ImportError: cannot import name '_args_from_interpreter_flags' from 'subprocess' (/home/user/mambaforge/envs/deeplysin/lib/python3.8/subprocess.py)
```

Please enter the corresponding virtual environment to remove the following statements:
```
cd "/home/.../miniconda3/envs/deeplysin/lib/python3.8/multiprocessing/
vi util.py
```

Remove ```from subprocess import _args_from_interpreter_flags```

## 2. 'prokka' or 'DBSCAN-SWA' error
If an error occurs:
```
ValueError: LOCUS line does not contain - at position 75 in date:
LOCUS       >NZ_CP107468.1       5461990 bp    DNA     linear       01-7月-2025
```
Change date format to 'en_US.UTF-8'
```
# Edit .bashrc
vi ~/.bashrc

# Add two line in the end
export LANG=en_US.UTF-8
export LC_TIME=en_US.UTF-8

# Active
source ~/.bashrc
```

# Reference database download
Web disk：
  Links：https://caiyun.139.com/w/i/2nc6pZzawLUay
  Password：5ivi
  
# Update
***1.lysins_finder.py (2022.10)***

See above 
<br>

***2.lysins_finder_super.py (for 'method to predict ppn', 2024.9)***

**Two method to predict ppn ('phispy' or 'DBSCAN-SWA')**
Install for dbscan-swa.py: please refer to [DBSCAN-SWA](https://github.com/HIT-ImmunologyLab/DBSCAN-SWA)

```
# usage
## two method to predict ppn ('phispy' or 'DBSCAN-SWA')
python lysins_finder_super.py
  -p /.../input_path/                               # genome sequence path, genome fasta file suffix is '.fna'
  -t Bacteria (or 'Virus')                          # prokka kingdom type; Bacteria or Virus (for phages)
  -c 0.95                                           # cdhit cluster cutoff
  -m hmmer (or rpsblast)                            # searching method 'hmmer' or 'rpsblast'
  -wkdir ./test/                                    # work directory
  -bp B                                             # 'B' for bacteria, 'P' for phage
  -ml 10000                                         # lower proteins molecular weight
  -mu 50000                                         # upper proteins molecular weight
  -pp DBSCAN_SWA                                    # prophage predict method ('phispy': phispy mode; 'DBSCAN_SWA': DBSCAN-SWA mode)
  -ds /path/bin/dbscan-swa.py                       # path of dbscan-swa.py, if prophage predict method is 'DBSCAN-SWA'
  -hdc ./db/hmm/lysin_reported_CBD.hmm              # CBD hmmer database path('.hmm' file)
  -rlc ./db/hmm/lysin_reported_CBD.txt              # reported lysin CBD domain ID table('.txt' file, hmmer)
  -hde ./db/hmm/lysin_reported_EAD.hmm              # EAD hmmer database path('.hmm' file)
  -rle ./db/hmm/lysin_reported_EAD.txt              # reported lysin EAD domain ID table('.txt' file, hmmer)
  -hc 1e-5                                          # hmmer evalue cutoff(hmmer)
  -hcov 80                                          # hmmer region coverage(hmmer)
  -hacc 50                                          # hmmer accuracy(hmmer)
  -hol 80                                           # hmmer cutoff of overlap in the same region(hmmer)
  -r ./ref.fasta                                    # reported lysin reference fasta (optional parammeter, comparative similarity with known reported sequences)
```
For **'lysin_reported_CBD.txt'** and **'lysin_reported_EAD.txt'**, the first colum is **'.hmm'** file prefix, Pfam ID.
<br>
<br>
***3.lysins_finder_super.py (for 'method to scan lysin domain', 2025.5)***

**Two method to scan lysin domain ('hmmer' or 'rpsblast')**

```
# usage
## two method to scan lysin domain ('hmmer' or 'rpsblast')
python lysins_finder_super.py
  -p /.../input_path/                               # genome sequence path, genome fasta file suffix is '.fna'
  -t Bacteria (or 'Virus')                          # prokka kingdom type; Bacteria or Virus (for phages)
  -c 0.95                                           # cdhit cluster cutoff
  -m rpsblast (or hmmer)                            # searching method 'hmmer' or 'rpsblast'
  -wkdir ./test/                                    # work directory
  -bp B                                             # 'B' for bacteria, 'P' for phage
  -ml 10000                                         # lower proteins molecular weight
  -mu 50000                                         # upper proteins molecular weight
  -pp DBSCAN_SWA                                    # prophage predict method ('phispy': phispy mode; 'DBSCAN_SWA': DBSCAN-SWA mode)
  -ds /path/bin/dbscan-swa.py                       # path of dbscan-swa.py, if prophage predict method is 'DBSCAN-SWA'
  -EI /path/EAD_info.csv                            # EAD information('.csv', rpsblast)
  -CI /path/CBD_info.csv                            # CBD information('.csv', rpsblast)
  -rc 1e-5                                          # rpsblast evalue cutoff(rpsblast)
  -rcov 80                                          # rpsblast region coverage(%, rpsblast)
  -rident 40                                        # rpsblast identity(%, rpsblast)
  -rol 80                                           # rpsblast cutoff of overlap in the same region(%, rpsblast)
  -rpsdb /path/pldb/pldb (index path)               # reported lysin rpsblast database path(need db index, rpsblast)
  -r ./ref.fasta                                    # reported lysin reference fasta (optional parammeter, comparative similarity with known reported sequences)
```
For **'CBD_info.csv'** and **'EAD_info.csv'**, the first colum is **'.smp'** file prefix, the second colum is domain name, the third colum is CDD id number and the fourth colum is domain length

***3.lysins_finder_PhageToFast.py (phage rapid mode, 2026.6)***

**rapid detection of phage process ('ORFipy or prodigal-gv')**
```
# please install ORFipy and prodigal-gv
pip install orfipy
conda install -c bioconda prodigal-gv

# usage
python lysins_finder_PhageToFast.py
  -p /.../input_path/                               # genome sequence path, genome fasta file suffix is '.fna'
  -c 0.95                                           # cdhit cluster cutoff
  -wkdir ./test/                                    # work directory
  --orf_method prodigal_gv                          # ORFs prediction method ('orfipy': ORFipy mode; 'prodigal_gv': prodigal-gv mode)
  --meta_mode                                       # Use metagenomic mode (default: True; Only in prodigal-gv mode)
  -ml 10000                                         # lower proteins molecular weight
  -mu 50000                                         # upper proteins molecular weight
  -m rpsblast (or hmmer)                            # searching method 'hmmer' or 'rpsblast'
  -EI /path/EAD_info.csv                            # EAD information('.csv', rpsblast)
  -CI /path/CBD_info.csv                            # CBD information('.csv', rpsblast)
  -rc 1e-5                                          # rpsblast evalue cutoff(rpsblast)
  -rcov 80                                          # rpsblast region coverage(%, rpsblast)
  -rident 40                                        # rpsblast identity(%, rpsblast)
  -rol 80                                           # rpsblast cutoff of overlap in the same region(%, rpsblast)
  -rpsdb /path/pldb/pldb (index path)               # reported lysin rpsblast database path(need db index, rpsblast)
  -r ./ref.fasta                                    # reported lysin reference fasta (optional parammeter, comparative similarity with known reported sequences)
```

# For result protein ID explainer:
<br>
<br>
<img width="555" height="681" alt="image" src="https://github.com/user-attachments/assets/3399a12b-700b-4882-a072-0780644d86f6" />

# Cition
If this software is useful, please cite:

Zhang Y, Li R, Zou G, et al. Discovery of Antimicrobial Lysins from the "Dark Matter" of Uncharacterized Phages Using Artificial Intelligence. Adv Sci (Weinh). Published online June 20, 2024. doi:10.1002/advs.202404049
