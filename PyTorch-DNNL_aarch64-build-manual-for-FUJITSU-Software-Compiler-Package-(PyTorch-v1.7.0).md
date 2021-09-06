# Build Instruction for PyTorch on Fujitsu Supercomputer PRIMEHPC FX1000/FX700

## Table of Contents

1. [Introduction](#1-Introduction)
1. [Environment and Prerequisites](#2-System-Configuration-and-Prerequisites)
1. [Installation Instructions](#3-Installation-procedure)
1. [Troubleshooting](#4-Troubleshooting)
1. [List of Software Version](#5-List-of-Software-Version)

## 1. Introduction

This document contains instructions for installing PyTorch on a Fujitsu Supercomputer PRIMEHPC FX1000 or FX700.  
It also provides sample instructions for installing and running several important models optimized for the FX1000 and FX700.

The PyTorch build instructions are designed to be installed on systems with direct access to the Internet (or via a proxy), as well as on systems without an external connection.
In this manual, the former is referred to as "online installation" and the latter as "offline installation".

For offline installation, you first download a set of necessary files beforehand on a system connected to the Internet (the "download system"),
and then transfer them to the system to be installed (the "target system").

Note that in the PyTorch build process, either you are doing an online or offline installation, you will download all the files first, and then build.
The only difference between the two is whether or not you transfer the downloaded files.

### 1.1. Terminology
The following terms and abbreviations are used in this manual.

|Terms/Abbr.|Meaning|
|-|-|
| Online Installation | Install PyTorch on a system with direct access to the Internet (or via proxy) |
| Offline Installation | Install PyTorch on a system that does not have direct access to the Internet |
| Target system | System on which PyTorch is to be installed |
| Download system | System for downloading the necessary files in advance for offline installation |
| TCS | FX1000's job execution scheduler and compiler library environment (Technical Computing Suite) |
| CP | FX700's compiler library environment (Compiler Package) |

## 2. System Configuration and Prerequisites

### 2.1. Download System

- OS: UNIX or Linux
- Following software is available: bash, python3, wget, git, unzip, tar, and curl
- Accessible to the Target System
- Sufficient free space in the file system
  The amount of downloaded data is as follows. (rounded up to one decimal place)  
  **20GB is required separately for the build**.

   |module |download amount |remarks|
  |-|-|-|
  | PyTorch itself (github.com) | 0.6GB | |
  | Various modules | 2.2GB | |
  | ResNet |--- | |
  | OpenNMT | 9.5GB | Including 1.3GB of temporary files |
  | BERT | 3.1GB | Includes 0.4GB of temporary files |
  | Mask RCNN | 39.1GB | Including 19.0GB temporary file |
  |-|-|-|
  | Total | 54.0GB | Includes 20.7GB of temporary files|

  The temporary files will be deleted after each module has finished downloading.
  Please note that the temporary files consumes disk space temporarily.    
  Please also note that the download destination directory will be under the PyTorch source directory. (This cannot be altered).

### 2.2. Target System

- PRIMEHPC FX1000 or FX700
- For FX700
  - RHEL 8.x or CentOS 8.x must be installed
  - If you want to use FCC, Compiler Package V10L20 must be installed
- The following packages and commands should be already installed  
  make gcc cmake libffi-devel gcc-gfortran numactl git patch unzip
  tk tcsh tcl lsof python3 pciutils  
- At least 75GB of free storage space.  

Please note that building and running on NFS may cause unexpected problems depending on the performance and configuration of the NFS server.  
It is recommended to use locally-attached storage or network storage that is fast enough.

### 2.3. Directory Structure after Installation

The directory structure after installation looks like this.
Note that the `PREFIX` cannot be changed from this location, so your build environment will be placed in the PyTorch source.
 
<pre>.
  PYTORCH_TOP (the top directory of the PyTorch sources you git cloned, note: this is not specified in env.src)
    +- scripts
        +- fujitsu = PREFIX = PYTORCH_INSTALL_PATH
	    +- down = DOWNLOAD_PATH
	    +- up = UPLOAD_PATH
	    +- VENV_NAME (directory name is specified in env.src)
	    +- .local (cannot be set in env.src)
	       +- bin, lib, ...
</pre>.

### 2.4. Proxy Settings

If your environment requires proxy to the external access, please set the following environment variables.  
(Replace "user", "pass", "proxy_url", and "port" with the ones appropriate for your environment.)  
  
```sh
$ export http_proxy=http://user:pass@proxy_url:port
$ export https_proxy=https://user:pass@proxy_url:port
```  
  
Note: curl, wget, git, and pip3 recognize the above environment variables, so edit of rc or .gitconfig is unnecessary.

## 3. Installation procedure

The general installation flow is as follows:

1. [Preparation (common)](#31-Preliminaries-Details)
   - [3.1-A. Download the PyTorch Source from Github](#31-A-Download-the-Source-from-Github)  
   - [3.1-B. Edit env.src](#31-B-Edit-envsrc)   
1. [Download](#32-Download-Detail)
   - [3.2-A. Download the Files for PyTorch](#32-A-Download-the-Files-for-PyTorch)
   - [3.2-B. (Optional) Download the Files for Sample Models](#32-B-Optional-Download-the-Files-for-Sample-Models)
   - [3.2-C. Transfer to the Target System](#32-C-Transfer-to-the-Target-System)   
1. [Build](#33-Installation-procedure-detailed)
   - [3.3-A. Build PyTorch](#33-A-Build-PyTorch)
   - [3.3-B. (Optional) Build Sample Models](#33-B-Optional-Build-Sample-Models)

### 3.1. Preliminaries (Details)

#### 3.1-A. Download the Source from Github

```sh
$ git clone https://github.com/fujitsu/pytorch.git
$ cd pytorch
$ git checkout -b fujitsu_v1.7.0_for_a64fx origin/fujitsu_v1.7.0_for_a64fx
$ cd scripts/fujitsu             # PREFIX
````

In the following examples, /home/user/pytorch/scripts/fujitsu is used as PREFIX.

#### 3.1-B. Edit env.src

`env.src` is located in `$PREFIX`.    
Set following two varaibles appropriately.

| Variable name | Meaning | Remarks |
|-|-|-|
| `PREFIX` | Absolute path of the `scripts/fujitsu` directory in the PyTorch. | Do not use `pwd` because scripts in different directories read it, which causes `pwd` unbiguous. |
| `TCSDS_PATH` | Base directory for TCS and CP | (Base directory: the directory containing bin, lib, etc.) |

### 3.2. Download (Detail)

In either case of online and offline installation, 
download all the files first.

#### 3.2-A. Download the Files for PyTorch

Run `checkout.sh` in the `scripts` directory.

```sh
$ pwd
/home/user/pytorch/scripts/fujitsu      # $PREFIX
$ bash checkout.sh                      # Download amount: 2.2GB
````

#### 3.2-B. (Optional) Download the Files for Sample Models

The sample models are located under `opennmt_build_pack`, `bert_build_pack`, and `mask_r_cnn_build_pack`.
**Go to each directory**, then run the scripts.

Each script will create temporary data during the download process.
The temporary data is deleted when the script finishes, but it consumes disk space temporarily,
so be careful about the disk space of the system you are downloading to.

  ```sh
  $ pwd
  /home/user/pytorch/scripts/fujitsu    # $PREFIX

  $ cd opennmt_build_pack
  $ bash dataset.sh                     # Download amount 6.8GB (including 1.2GB of temporary data)
  $ bash checkout.sh
  $ cd ..

  $ cd bert_build_pack
  $ bash checkout.sh                    # Download 1.8GB (including 0.3GB of temporary data)
  $ cd transformers
  $ . /prepare.sh                       # Download 1.3GB (including 0.2GB of temporary data)
  $ cd ..
  
  $ cd mask_r_cnn_build_pack
  $ bash checkout.sh                    # Download 0.2GB (including 0.003GB of temporary data)
  $ bash dataset.sh                     # Download 38.9GB (including 21GB of temporary data)
  $ cd ..
  ```

#### 3.2-C. Transfer to the Target System

This section is only for offline installation.
If you are installing on an Internet-connected system, skip this section and go to 3.3.

Transfer all the files in the PyTorch source directory.

We do not describe the transfer method, as it depends on your system configuration.  
Use scp, ftp, a shared filesystem, or any other method appropriate for your system.

### 3.3. Installation procedure (detailed)

#### 3.3-A. Build PyTorch

Run `submit_build.sh`.
please notice that `submit_build.sh` contains environment variables that the actual build scripts are reffereing,
so direct running of the numbered scripts will not work.

The following example shows how to install with an interactive shell.  
The approximate time is shown as a comment in each command (measured on an FX700 2.0GHz 48core).    
If you are using a job control system, modify the script according to the syntax of your job control system and submit the job.

```sh
$ pwd
/home/user/pytorch/scripts/fujitsu      # $PREFIX

$ bash submit_build.sh                  # About 70 minutes on FX700
```

Run resnet50 to check if it was built correctly.  
The following shows how to confirm execution.  
Since the execution speed of deep learning models can vary by 10~20%,
you can use the execution speed described in this manual as a guide,
and if it is within the certain range, your build is OK.
Also, keep in mind that the settings of the sample model is not optimal (the firstest).

```sh
$ pwd
/home/user/pytorch/scripts/fujitsu      # $PREFIX

$ bash submit_train.sh                  # 1 node, 1 process, 48 cores, dummy data (2 minutes)
$ bash submit_val.sh                    # 1 node, 1 process, 48 cores, dummy data (4 minutes)
$ bash submit_train_multi.sh            # 1 node, 1 process, 12 cores/process, dummy data (4 minutes)
$ bash submit_val_multi.sh              # 1 node, 4 processes, 12 cores/process, dummy data (3 minutes)
```

`submit_train.sh` and `submit_val.sh` output the execution time of one step (training and inference, respectively).
The following is an example of output from `submit_train.sh` on FX700 (2.0GHz). 2.5 seconds per step is normal.

  ```
  $ bash submit_train.sh
  >> script option: Namespace(batch=256, itr=20, lr=0.001, momentum=0.9, trace=False, type='cpu_mkltensor', weight_decay=0.0)
  ## Start Training
  [ 1] loss: 7.326 time: 2.982 s
  [ 2] loss: 5.110 time: 2.547 s
  [ 3] loss: 1.274 time: 2.546 s
  [ 4] loss: 0.013 time: 2.556 s
  [ 5] loss: 0.000 time: 2.538 s            # Since we are training with dummy data,
  [ 6] loss: 0.000 time: 2.563 s            # the loss value goes to zero immediately.
  [ 7] loss: 0.000 time: 2.535 s
  [ 8] loss: 0.000 time: 2.555 s
  [ 9] loss: 0.000 time: 2.545 s
    (snip)
  ```

The output format of `submit_val.sh` is similar to this.
`submit_val.sh` runs two parameters: the running time of one step is around 1.5 seconds for 512 batches, and around 3 seconds for 1024 batches.

`submit_train_multi.sh` and `submit_val_multi.sh` run data-parallel training and inference in 4 processes.
It runs a different model than the one used in the test of one process, with different parameters.
The following is an example output of `submit_train_multi.sh` on FX700 (2.0GHz).
If the total value of 4 processes is more than 100 img/sec, the build is fine.

```
  (snip)
Running benchmark...
Iter #0: 26.8 img/sec per CPU # This value is for the rank0 process.
Iter #1: 26.8 img/sec per CPU
Iter #2: 26.9 img/sec per CPU
Iter #3: 26.9 img/sec per CPU
Iter #4: 26.9 img/sec per CPU
Img/sec per CPU: 26.9 +-0.1
Total img/sec on 4 CPU(s): 107.4 +-0.2 # This value is the sum of 4 processes
```

`submit_val_multi.sh` performs inference in 4 parallel, but in the case of inference, each process executes asynchronously, so we cannot provide an estimate of execution time.
If it runs successfully until the end, then PyTorch is built correctly.

#### 3.3-B. (Optional) Build Sample Models

The sample models can be found under `opennmt_build_pack`, `bert_build_pack`, and `mask_r_cnn_build_pack`.
**Go to each directory** and run the script.

The following shows how to build and check the execution.  
Since the execution speed of deep learning models can vary by 10~20%,
you can use the execution speed described in this manual as a guide,
and if it is within the certain range, your build is OK.
Also, keep in mind that the settings of the sample model is not optimal (the firstest).

#### OpenNMT

Located in the `opennmt_build_pack` distribution.

https://github.com/OpenNMT/OpenNMT-py  
Tag: v1.1.1 (2020/3/20)

The following example shows how to install with an interactive shell.  
The approximate time is shown as a comment in each command (measured on an FX700 2.0GHz 48core).    
If you are using a job control system, modify the script according to the syntax of your job control system and submit the job.

  ```sh
  $ pwd
  /home/user/pytorch/scripts/fujitsu    # $PREFIX

  $ cd opennmt_build_pack
  $ bash submit_build.sh                # Model building (50 minutes)

  $ cd opennmt-py
  $ bash submit_prepare.sh              # Prepare training data (30 min)

 FX700:
  $ bash submit_opennmt_fx700.sh        # Run the model (2 minutes)
 FX1000:
  $ pjsub submit_opennmt.sh             # Run model
  ````

The following is the output of the run. (FX700 results below; FX1000 is about 10% faster)  
The last line shows the average execution time per step and word processing speed per second.  
If the values are similar to these results with an expected speed variation of 10%, the system is working properly.

  ```
  [2021-08-11 08:20:04,374 INFO] Step    6/   10; acc:   2.74; ppl: 2.08e+05; xent: 12.24; lr: 0.03341; 3118/3934 tok/s;     11 sec
  [2021-08-11 08:20:06,169 INFO] Step    7/   10; acc:   2.35; ppl: 9.70e+05; xent: 13.79; lr: 0.03125; 3202/3968 tok/s;     13 sec
  [2021-08-11 08:20:07,993 INFO] Step    8/   10; acc:   2.06; ppl: 1.67e+06; xent: 14.33; lr: 0.02946; 3248/3996 tok/s;     15 sec
  [2021-08-11 08:20:09,871 INFO] Step    9/   10; acc:   1.86; ppl: 2.17e+06; xent: 14.59; lr: 0.02795; 3284/3997 tok/s;     17 sec
  [2021-08-11 08:20:11,703 INFO] Step   10/   10; acc:   1.69; ppl: 2.11e+06; xent: 14.56; lr: 0.02665; 3300/3977 tok/s;     19 sec
  [2021-08-11 08:20:12,141 INFO] Saving checkpoint demo-model-transformer_step_10.pt
  [2021-08-11 08:20:14,018 INFO] Total Data loading time (ignore first step): 794.86847 ms
  [2021-08-11 08:20:14,018 INFO] Average : 1.8770 [sec/3850batch], 3977.0139 [tok/s]
  ```

#### BERT

Located in the `bert_build_pack` distribution.

https://github.com/huggingface/transformers  
Tag: v3.4.0 (2020/10/20)

BERT performs two types of tasks.

The following example shows how to install with an interactive shell.  
The approximate time is shown as a comment in each command (measured on an FX700 2.0GHz 48core).    
If you are using a job control system, modify the script according to the syntax of your job control system and submit the job.

  ```sh
  $ pwd
  /home/user/pytorch/scripts/fujitsu	# $PREFIX

  $ cd bert_build_pack
  $ bash submit_build.sh                # Build the model (10 min.)

  $ cd transformers

 FX700:
  $ bash submit_bert_lm_fx700.sh        # Run the first task (6 min.)
  $ bash submit_bert_mrpc_fx700.sh      # Run the second task (4 min.)
 FX1000:
  $ pjsub submit_bert_lm.sh             # Run the first task
  $ pjsub submit_bert_mrpc.sh           # Run the second task
  ```

The following is the output of the run. (FX700 results below; FX1000 is about 10% faster)  
The last line shows the average execution time per step and word processing speed per second.  
If the values are similar to these results with an expected speed variation of 10%, the system is working properly.

The first task (pretraining):

  ```
  08/11/2021 19:39:25 - INFO - __main__ -   ***** Running training *****
  08/11/2021 19:39:25 - INFO - __main__ -     Num examples = 4800
  08/11/2021 19:39:25 - INFO - __main__ -     Num Epochs = 1
  08/11/2021 19:39:25 - INFO - __main__ -     Instantaneous batch size per device = 2
  08/11/2021 19:39:25 - INFO - __main__ -     Total train batch size (w. parallel, distributed & accumulation) = 4
  08/11/2021 19:39:25 - INFO - __main__ -     Gradient Accumulation steps = 1
  08/11/2021 19:39:25 - INFO - __main__ -     Total optimization steps = 20
  08/11/2021 19:39:26 - INFO - __main__ -   step =    0, loss = 2.96113
  08/11/2021 19:39:27 - INFO - __main__ -   step =    1, loss = 6.45433
  	(snip)
  08/11/2021 19:39:49 - INFO - __main__ -   step =   19, loss = 61.14571
  08/11/2021 19:39:49 - INFO - __main__ -   Averages: 1.0733 s/iter 3.7268 batch/s  ## <- HERE
  08/11/2021 19:39:49 - INFO - __main__ -   Epoch Overhead: 0.0001 s
  ```

The second task (fine tuning):


  ```
  08/11/2021 19:43:25 - INFO - __main__ -   ***** Running training *****
  08/11/2021 19:43:25 - INFO - __main__ -     Num examples = 3668
  08/11/2021 19:43:25 - INFO - __main__ -     Num Epochs = 1
  08/11/2021 19:43:25 - INFO - __main__ -     Instantaneous batch size per device = 16
  08/11/2021 19:43:25 - INFO - __main__ -     Total train batch size (w. parallel, distributed & accumulation) = 32
  08/11/2021 19:43:25 - INFO - __main__ -     Gradient Accumulation steps = 1
  08/11/2021 19:43:25 - INFO - __main__ -     Total optimization steps = 20
  08/11/2021 19:43:26 - INFO - __main__ -   step =    0, loss = 0.68342
  08/11/2021 19:43:27 - INFO - __main__ -   step =    1, loss = 1.38550
        (snip)
  08/11/2021 19:43:50 - INFO - __main__ -   step =   19, loss = 12.96724
  08/11/2021 19:43:50 - INFO - __main__ -   Averages: 1.1420 s/iter 28.0216 batch/s   ## <- HERE
  08/11/2021 19:43:50 - INFO - __main__ -   Epoch Overhead: 0.0001 s
  08/11/2021 19:43:50 - INFO - __main__ -
  ```

#### Mask R-CNN

Located in the `mask_r_cnn_build_pack` distribution.

https://github.com/facebookresearch/detectron2  
Tag: v0.2.1 (2020/7/30)

The following example shows how to install with an interactive shell.  
The approximate time is shown as a comment in each command (measured on an FX700 2.0GHz 48core).    
If you are using a job control system, modify the script according to the syntax of your job control system and submit the job.

  ```sh
  $ pwd
  /home/user/pytorch/scripts/fujitsu	# $PREFIX

  $ cd mask_r_cnn_build_pack
  $ bash submit_build.sh                # Build the model (8 min.)

  $ cd detectron2

 FX700:
  $ bash submit_mask_r_cnn_fx700.sh     # Run the model (3 min.)
 FX1000:
  $ pjsub submit_mask_r_cnn.sh          # Run the model
  ```

The following is the output of the run. (FX700 results below; FX1000 is about 10% faster)  
The last line shows the average execution time per step and word processing speed per second.  
If the values are similar to these results with an expected speed variation of 10%, the system is working properly.

  ```
  [08/11 21:40:58 d2.engine.train_loop]: Starting training from iteration 0
  [08/11 21:41:02 d2.utils.events]:  iter: 0  total_loss: 10.284  loss_cls: 7.868  loss_box_reg: 0.009  loss_mask: 0.686  loss_rpn_cls: 0.980  loss_rpn_loc: 0.740  data_time: 1.0702  lr: 0.000003
  [08/11 21:41:05 d2.utils.events]:  eta: 0:00:56  iter: 1  total_loss: 9.658  loss_cls: 7.399  loss_box_reg: 0.008  loss_mask: 0.693  loss_rpn_cls: 1.031  loss_rpn_loc: 0.528  data_time: 0.6659  lr: 0.000005
      (snip)
  [08/11 21:42:03 d2.utils.events]:  eta: 0:00:03  iter: 19  total_loss: 2.744  loss_cls: 0.893  loss_box_reg: 0.024  loss_mask: 0.699  loss_rpn_cls: 0.690  loss_rpn_loc: 0.520  time: 3.2005  data_time: 0.3271  lr: 0.000050
  [08/11 21:42:03 d2.engine.train_loop]: Averages: 3.2556 s/iter 1.2286 image/s  ## <- HERE
  [08/11 21:42:03 d2.engine.hooks]: Overall training speed: 18 iterations in 0:00:57 (3.2006 s / it)
  ```

## 4. Troubleshooting

### During the offline installation of mask_rcnn_build_pack, I got the following error in '4_pycocotools.sh`

```
Reading https://pypi.org/simple/
Download error on https://pypi.org/simple/: [Errno -2] Name or service not known -- Some packages may not be found!
No local packages or working download links found for matplotlib>=2.1.0
error: Could not find suitable distribution for Requirement.parse('matplotlib>=2.1.0')
```

You get this message if `git` is not installed on the target system.  
(matplotlib has been downloaded with `checkout.sh`, but it deteremines its version with `git` during installation)

Please install `git` on the target system.

## 5. List of Software Version

| Software | Version | License | Remarks |
|-|-|-|-|
| Python  | 3.8.2             | GPL        | |
| PyTorch | 1.7.0a0+af84b7e   | BSD-3      | |
| oneDNN  | v2.1.0L01_aarch64 |            | |
| Horovod | 0.20.3            | Apache 2.0 | |

### pip3 list

The following list is the results of the installation on 8/11/2021.
The different version will be used depending on the date and time of the installation.

```
$ pip3 list
Package                Version            Location
---------------------- ------------------ --------------------------------------------------------------------------------
absl-py                0.9.0
attrs                  20.2.0
cachetools             4.1.0
certifi                2020.6.20
cffi                   1.14.0
chardet                3.0.4
click                  7.1.2
cloudpickle            1.6.0
ConfigArgParse         1.2.3
coverage               5.1
cycler                 0.10.0
Cython                 0.29.21
dataclasses            0.6
detectron2             0.2                /home/user/pytorch_ci_0811/scripts/fujitsu/mask_r_cnn_build_pack/detectron2
filelock               3.0.12
Flask                  1.1.2
future                 0.18.2
fvcore                 0.1.3.post20210227
google-auth            1.14.3
google-auth-oauthlib   0.4.1
grpcio                 1.28.0
h5py                   2.8.0
horovod                0.20.3
hypothesis             6.0.2
idna                   2.9
iniconfig              1.1.1
iopath                 0.1.4
itsdangerous           1.1.0
Jinja2                 2.11.2
joblib                 1.0.0
kiwisolver             1.3.1
Markdown               3.2.2
MarkupSafe             1.1.1
matplotlib             3.3.4
mock                   4.0.3
numpy                  1.19.0
oauthlib               3.1.0
packaging              20.4
Pillow                 7.2.0
pip                    20.1
pkgconfig              1.5.1
pluggy                 0.13.1
portalocker            2.2.1
protobuf               3.11.3
psutil                 5.7.0
py                     1.9.0
pyasn1                 0.4.8
pyasn1-modules         0.2.8
pybind11               2.6.1
pycocotools            2.0.2
pycparser              2.20
pydot                  1.4.2
pyonmttok              1.18.3
pyparsing              2.4.7
pytest                 6.1.1
pytest-runner          5.2
python-dateutil        2.8.1
PyYAML                 5.3.1
regex                  2020.11.13
requests               2.23.0
requests-oauthlib      1.3.0
rsa                    4.0
sacremoses             0.0.43
scikit-learn           0.22.1
scipy                  1.5.2
semantic-version       2.8.5
sentencepiece          0.1.90
setuptools             46.2.0
setuptools-rust        0.11.6
six                    1.15.0
sortedcontainers       2.3.0
tabulate               0.8.9
tensorboard            2.2.1
tensorboard-plugin-wit 1.6.0.post3
termcolor              1.1.0
tokenizers             0.9.2
toml                   0.10.1
torch                  1.7.0a0
torchtext              0.4.0
torchvision            0.8.0a0+a1e526b
tqdm                   4.30.0
transformers           3.4.0              /home/user/pytorch_ci_0811/scripts/fujitsu/bert_build_pack/transformers/src
typing-extensions      3.7.4.3
urllib3                1.25.9
waitress               1.4.3
Werkzeug               1.0.1
wheel                  0.34.2
yacs                   0.1.8
```

## Copyright
  Copyright RIKEN, Japan 2021  
  Copyright FUJITSU LIMITED 2021
