# PyTorch-DNNL_aarch64 build manual for GCC(PyTorch v1.5.0)

## Requirements

Currently, PyTorch-DNNL_aarch64 support for ARMv8-A with SVE. If you run PyTorch-DNNL_aarch64 on CPUs without SVE, it will be aborted because of undefined instruction exception. 

### Verified environment

| **Hardware**      | Fujitsu FX1000 / FX700    |
| ------------ | ----------------------- |
| **OS**       | RedHad 8.1 / Centos 8.1 |
| **Compiler** |   GCC 8.3.1 20190507    |


## Installation

1. Download PyTorch from the repository.

```
git clone -b fujitsu_v1.5.0_for_a64fx https://github.com/fujitsu/pytorch.git
```

2. Update submodule.

```
cd pytorch
git submodule update --init --recursive
```

3. Download and pre-build DNNL_aarch64.

```
pushd third_party/ideep
mv mkl-dnn mkl-dnn_bak
git clone -b release_base_0.21 https://github.com/fujitsu/dnnl_aarch64.git mkl-dnn
pushd mkl-dnn
git submodule update --init --recursive
mkdir third_party/build_xed_aarch64
pushd third_party/build_xed_aarch64/
../xbyak_translator_aarch64/translator/third_party/xed/mfile.py --shared examples install
cd kits/
ln -sf xed-install-base-* xed
popd
popd
popd
```

4. Install the required Python module.

```
pip3 install pyyaml cython numpy
```

5. Build PyTorch-DNNL_aarch64.

```
export LD_LIBRARY_PATH=`pwd`/third_party/ideep/mkl-dnn/third_party/build_xed_aarch64/kits/xed/lib:${LD_LIBRARY_PATH}
USE_NATIVE_ARCH=1 python3 setup.py install
```

## Operation check(Resnet50)

- Please see wiki for optimization methods for FX700/FX1000.

### Training

```
$ python3 scripts/fujitsu/test_train.py --batch 32 --itr 5 --type cpu_mkltensor
```

### Evaluate

```
$ python3 scripts/fujitsu/test_eval.py --batch 32 --itr 5 --type cpu_mkltensor
```

## Acknowledgments

The torch/csrc/autograd/engine.cpp has been modified by Dr. Kuroda and Mr. Ando of RIKEN to use oneDNN efficiently in aarch64.

## Copyright

Copyright FUJITSU LIMITED 2020